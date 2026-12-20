import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

DB_PATH = str(Path(os.getenv("HAWORTHIA_DB_PATH", "haworthia_omics.db")).expanduser())
IMG_DIR = str(Path(os.getenv("HAWORTHIA_IMAGE_DIR", "local_images")).expanduser())


def _remove_legacy_hybrid_column(conn):
    columns = {
        row[1] for row in conn.execute("PRAGMA table_info(taxonomy)").fetchall()
    }
    if "is_hybrid" not in columns:
        return None

    backup_dir = Path("backups") / "migrations"
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = backup_dir / f"haworthia_omics_before_remove_hybrid_{timestamp}.db"
    backup_conn = sqlite3.connect(backup_path)
    try:
        conn.backup(backup_conn)
    finally:
        backup_conn.close()

    conn.execute("ALTER TABLE taxonomy DROP COLUMN is_hybrid")
    conn.commit()
    return str(backup_path.resolve())


def init_db():
    Path(DB_PATH).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(IMG_DIR).expanduser().mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS taxonomy
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  species TEXT, variant TEXT)''')
    conn.commit()
    _remove_legacy_hybrid_column(conn)
    c.execute('''CREATE TABLE IF NOT EXISTS images
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  tax_id INTEGER, orig_path TEXT, seg_path TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS prototypes
                 (tax_id INTEGER PRIMARY KEY, feature_blob BLOB)''')
    c.execute('''CREATE TABLE IF NOT EXISTS prototype_clusters
                 (tax_id INTEGER,
                  cluster_index INTEGER,
                  feature_blob BLOB,
                  sample_count INTEGER,
                  PRIMARY KEY (tax_id, cluster_index))''')
    c.execute('''CREATE TABLE IF NOT EXISTS operation_log
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  created_at TEXT NOT NULL,
                  action TEXT NOT NULL,
                  tax_id INTEGER,
                  species TEXT,
                  variant TEXT,
                  image_id INTEGER,
                  item_count INTEGER NOT NULL DEFAULT 1,
                  details TEXT NOT NULL DEFAULT '')''')
    c.execute('''CREATE TABLE IF NOT EXISTS appearance_quality_cache
                 (image_id INTEGER PRIMARY KEY,
                  seg_mtime_ns INTEGER NOT NULL,
                  quality_score REAL NOT NULL,
                  suspicious INTEGER NOT NULL)''')
    c.execute(
        "CREATE INDEX IF NOT EXISTS idx_images_tax_id_id ON images(tax_id, id)"
    )
    c.execute(
        "CREATE INDEX IF NOT EXISTS idx_taxonomy_name "
        "ON taxonomy(species COLLATE NOCASE, variant COLLATE NOCASE)"
    )
    c.execute(
        "CREATE INDEX IF NOT EXISTS idx_operation_log_created "
        "ON operation_log(created_at DESC, id DESC)"
    )
    conn.commit()
    conn.close()

def build_taxonomy_affinity_matrix():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, species, variant FROM taxonomy")
    taxa = c.fetchall()
    conn.close()

    id_to_idx = {t[0]: i for i, t in enumerate(taxa)}
    n = len(taxa)
    affinity = torch.zeros((n, n))
    for i, t1 in enumerate(taxa):
        for j, t2 in enumerate(taxa):
            if t1[0] == t2[0]:
                affinity[i, j] = 1.0
            elif t1[1] == t2[1]:
                affinity[i, j] = 0.5
            else:
                affinity[i, j] = 0.0
    return affinity, id_to_idx

def _spherical_kmeans_refine(points, init_centers, n_iter=15):
    centers = init_centers.astype(np.float32).copy()
    centers /= np.clip(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8, None)
    for _ in range(n_iter):
        sims = points @ centers.T
        labels = np.argmax(sims, axis=1)
        new_centers = []
        for cid in range(len(centers)):
            members = points[labels == cid]
            if len(members) > 0:
                c = members.mean(axis=0)
                c /= max(float(np.linalg.norm(c)), 1e-8)
                new_centers.append(c)
        if not new_centers:
            break
        new_arr = np.vstack(new_centers).astype(np.float32)
        if new_arr.shape == centers.shape and float(np.max(np.abs(new_arr - centers))) < 1e-5:
            centers = new_arr
            break
        centers = new_arr
    return centers


def select_adaptive_subprototypes(
    features_by_tax,
    max_prototypes=10,
    min_cluster_size=2,
):
    """
    Auto-calibrate intra-taxon compactness across the catalog so monomorphic taxa
    keep 1 single prototype while polymorphic taxa scale freely up to max_prototypes
    without letting isolated 1-image outliers block genuine morphotype splitting.
    """
    norm_by_tax = {}
    single_centers = {}
    p90_spreads = []

    for tax_id, raw in features_by_tax.items():
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        arr = arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8, None)
        norm_by_tax[tax_id] = arr
        c0 = arr.mean(axis=0)
        c0 /= max(float(np.linalg.norm(c0)), 1e-8)
        single_centers[tax_id] = c0
        if len(arr) >= 4:
            dists = 1.0 - (arr @ c0)
            p90_spreads.append(float(np.percentile(dists, 90)))

    q25 = float(np.percentile(p90_spreads, 25)) if p90_spreads else 0.006
    split_radius = max(1.85 * q25, 0.008)
    min_sep = 0.50 * split_radius

    results = {}
    for tax_id, z in norm_by_tax.items():
        n = len(z)
        c0 = single_centers[tax_id]
        if n < max(4, min_cluster_size * 2) or max_prototypes <= 1:
            results[tax_id] = (c0.reshape(1, -1).astype(np.float32), [n])
            continue

        # 仅剔除缺乏同伴的孤立单图异常点，保留2张及以上的稀有亚型簇
        sim_mat = np.clip(z @ z.T, -1.0, 1.0)
        np.fill_diagonal(sim_mat, -9.0)
        kth = min(max(1, min_cluster_size - 1), n - 1)
        top_peer_sims = np.sort(sim_mat, axis=1)[:, -kth]
        peer_dist = 1.0 - top_peer_sims
        nn_gate = max(3.2 * split_radius, 0.12)
        core_z = z[peer_dist <= nn_gate]
        if len(core_z) < max(4, min_cluster_size * 2):
            core_z = z

        c_core = core_z.mean(axis=0)
        c_core /= max(float(np.linalg.norm(c_core)), 1e-8)
        centers = c_core.reshape(1, -1).astype(np.float32)
        upper_k = min(int(max_prototypes), max(1, len(core_z) // max(min_cluster_size, 2)))

        while len(centers) < upper_k:
            dists_to_c = 1.0 - (core_z @ centers.T).max(axis=1)
            uncovered_idx = np.nonzero(dists_to_c > split_radius)[0]
            if len(uncovered_idx) < min_cluster_size:
                break

            # 在尚未覆盖的样本中优先选取局部同伴最多的种子点，兼顾远离度
            u_vecs = core_z[uncovered_idx]
            u_peer_sims = u_vecs @ u_vecs.T
            peer_support = (u_peer_sims >= (1.0 - split_radius)).sum(axis=1)
            best_local = int(np.lexsort((dists_to_c[uncovered_idx], peer_support))[-1])
            seed = u_vecs[best_local:best_local + 1]

            cand = _spherical_kmeans_refine(core_z, np.vstack([centers, seed]), n_iter=15)

            # 剔除样本数过少的伪簇并合并间距过近的冗余中心，而不是直接中断整个分裂循环
            assign = np.argmax(core_z @ cand.T, axis=1)
            counts_core = np.bincount(assign, minlength=len(cand))
            keep = [i for i, cnt in enumerate(counts_core) if int(cnt) >= min_cluster_size]
            if len(keep) <= len(centers):
                break
            cand = cand[keep]
            cand = _spherical_kmeans_refine(core_z, cand, n_iter=8)

            dedup = [cand[0]]
            for vec in cand[1:]:
                if all(1.0 - float(np.dot(vec, prev)) >= min_sep for prev in dedup):
                    dedup.append(vec)
            if len(dedup) <= len(centers):
                break
            centers = _spherical_kmeans_refine(core_z, np.vstack(dedup), n_iter=8)

        final_assign = np.argmax(z @ centers.T, axis=1)
        final_counts = np.bincount(final_assign, minlength=len(centers))
        nonzero = [i for i, cnt in enumerate(final_counts) if int(cnt) > 0]
        if not nonzero:
            results[tax_id] = (c0.reshape(1, -1).astype(np.float32), [n])
        else:
            centers = centers[nonzero]
            final_assign = np.argmax(z @ centers.T, axis=1)
            final_counts = np.bincount(final_assign, minlength=len(centers)).tolist()
            results[tax_id] = (centers.astype(np.float32), [int(x) for x in final_counts])

    return results


def update_prototypes_in_db(class_features, prototypes_per_taxon=0, max_prototypes=10):
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
    from sklearn.cluster import KMeans

    adaptive_results = None
    if int(prototypes_per_taxon) <= 0:
        np_features = {
            tax_id: torch.stack(feats).numpy().astype(np.float32)
            for tax_id, feats in class_features.items()
        }
        adaptive_results = select_adaptive_subprototypes(
            np_features, max_prototypes=max_prototypes, min_cluster_size=2
        )

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    for tax_id, feats in class_features.items():
        stacked = torch.stack(feats)
        mean_feat = stacked.mean(dim=0)
        mean_feat = F.normalize(mean_feat, p=2, dim=0)
        blob = mean_feat.numpy().astype(np.float32).tobytes()
        c.execute("REPLACE INTO prototypes (tax_id, feature_blob) VALUES (?, ?)", (tax_id, blob))

        c.execute("DELETE FROM prototype_clusters WHERE tax_id = ?", (tax_id,))
        if adaptive_results is not None:
            centers, counts = adaptive_results[tax_id]
        else:
            cluster_count = min(max(1, int(prototypes_per_taxon)), len(stacked))
            if cluster_count == 1:
                centers = mean_feat.unsqueeze(0).numpy()
                counts = [len(stacked)]
            else:
                feature_array = stacked.numpy().astype(np.float32)
                fitted = KMeans(n_clusters=cluster_count, n_init=10, random_state=42).fit(feature_array)
                centers = fitted.cluster_centers_.astype(np.float32)
                centers /= np.linalg.norm(centers, axis=1, keepdims=True).clip(min=1e-8)
                counts = np.bincount(fitted.labels_, minlength=cluster_count).tolist()

        for cluster_index, (center, sample_count) in enumerate(zip(centers, counts)):
            c.execute(
                "INSERT INTO prototype_clusters "
                "(tax_id, cluster_index, feature_blob, sample_count) VALUES (?, ?, ?, ?)",
                (tax_id, cluster_index, center.astype(np.float32).tobytes(), int(sample_count))
            )
    conn.commit()
    conn.close()

def get_all_prototypes():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT taxonomy.id, taxonomy.species, taxonomy.variant, prototypes.feature_blob
                 FROM prototypes JOIN taxonomy ON prototypes.tax_id = taxonomy.id
                 ORDER BY taxonomy.species COLLATE NOCASE,
                          taxonomy.variant COLLATE NOCASE,
                          taxonomy.id""")
    rows = c.fetchall()
    conn.close()
    return rows


def get_all_cluster_prototypes():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT taxonomy.id, taxonomy.species, taxonomy.variant,
                        prototype_clusters.cluster_index,
                        prototype_clusters.feature_blob,
                        prototype_clusters.sample_count
                 FROM prototype_clusters
                 JOIN taxonomy ON prototype_clusters.tax_id = taxonomy.id
                 ORDER BY taxonomy.species COLLATE NOCASE,
                          taxonomy.variant COLLATE NOCASE,
                          taxonomy.id, prototype_clusters.cluster_index""")
    rows = c.fetchall()
    if not rows:
        c.execute("""SELECT taxonomy.id, taxonomy.species, taxonomy.variant,
                            0, prototypes.feature_blob, 0
                     FROM prototypes JOIN taxonomy ON prototypes.tax_id = taxonomy.id
                     ORDER BY taxonomy.species COLLATE NOCASE,
                              taxonomy.variant COLLATE NOCASE,
                              taxonomy.id""")
        rows = c.fetchall()
    conn.close()
    return rows

# 追加至 database.py 尾部

def insert_taxonomy(species: str, variant: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id FROM taxonomy WHERE species=? AND variant=?",
              (species, variant))
    existing = c.fetchone()
    if existing:
        tax_id = existing[0]
        is_new = False
    else:
        c.execute("INSERT INTO taxonomy (species, variant) VALUES (?, ?)",
                  (species, variant))
        tax_id = c.lastrowid
        is_new = True
    conn.commit()
    conn.close()
    return tax_id, is_new

def get_image_count_by_tax(tax_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM images WHERE tax_id=?", (tax_id,))
    count = c.fetchone()[0]
    conn.close()
    return count

def insert_image_record(tax_id: int, orig_path: str, seg_path: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO images (tax_id, orig_path, seg_path) VALUES (?, ?, ?)",
              (tax_id, orig_path, seg_path))
    conn.commit()
    conn.close()

def get_taxonomy_records():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT id, species, variant FROM taxonomy "
        "ORDER BY species COLLATE NOCASE, variant COLLATE NOCASE, id"
    )
    records = c.fetchall()
    conn.close()
    return records

def delete_taxonomy_cascade(tax_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    taxonomy = c.execute(
        "SELECT species, variant FROM taxonomy WHERE id = ?", (tax_id,)
    ).fetchone()
    c.execute("SELECT orig_path, seg_path FROM images WHERE tax_id = ?", (tax_id,))
    paths = c.fetchall()
    for op, sp in paths:
        if os.path.exists(op): os.remove(op)
        if os.path.exists(sp): os.remove(sp)
    c.execute(
        "DELETE FROM appearance_quality_cache "
        "WHERE image_id IN (SELECT id FROM images WHERE tax_id = ?)",
        (tax_id,),
    )
    c.execute("DELETE FROM images WHERE tax_id = ?", (tax_id,))
    c.execute("DELETE FROM prototypes WHERE tax_id = ?", (tax_id,))
    c.execute("DELETE FROM prototype_clusters WHERE tax_id = ?", (tax_id,))
    c.execute("DELETE FROM taxonomy WHERE id = ?", (tax_id,))
    conn.commit()
    conn.close()
    return {
        "tax_id": tax_id,
        "species": taxonomy[0] if taxonomy else "",
        "variant": taxonomy[1] if taxonomy else "",
        "image_count": len(paths),
        "deleted": taxonomy is not None,
    }


def get_all_image_records():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, orig_path, seg_path FROM images")
    records = c.fetchall()
    conn.close()
    return records


def get_taxonomy_records_with_counts():
    """Return the alphabetized catalog with image/prototype coverage in one query."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        SELECT taxonomy.id, taxonomy.species, taxonomy.variant,
               COUNT(images.id) AS image_count,
               CASE
                   WHEN prototypes.tax_id IS NOT NULL
                     OR clustered.tax_id IS NOT NULL THEN 1
                   ELSE 0
               END AS has_prototype
        FROM taxonomy
        LEFT JOIN images ON images.tax_id = taxonomy.id
        LEFT JOIN prototypes ON prototypes.tax_id = taxonomy.id
        LEFT JOIN (
            SELECT DISTINCT tax_id FROM prototype_clusters
        ) AS clustered ON clustered.tax_id = taxonomy.id
        GROUP BY taxonomy.id, taxonomy.species, taxonomy.variant,
                 prototypes.tax_id, clustered.tax_id
        ORDER BY taxonomy.species COLLATE NOCASE,
                 taxonomy.variant COLLATE NOCASE,
                 taxonomy.id
        """
    )
    records = c.fetchall()
    conn.close()
    return records


def get_image_records_by_tax(tax_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT id, tax_id, orig_path, seg_path FROM images WHERE tax_id = ? ORDER BY id",
        (tax_id,),
    )
    records = c.fetchall()
    conn.close()
    return records


def get_image_records_page(tax_id: int, page: int, page_size: int):
    """Return one image page and its total without loading the complete gallery."""
    page_size = min(max(int(page_size), 1), 48)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    total = c.execute(
        "SELECT COUNT(*) FROM images WHERE tax_id = ?", (tax_id,)
    ).fetchone()[0]
    total_pages = max(1, (total + page_size - 1) // page_size)
    page = min(max(int(page), 1), total_pages)
    c.execute(
        "SELECT id, tax_id, orig_path, seg_path FROM images "
        "WHERE tax_id = ? ORDER BY id LIMIT ? OFFSET ?",
        (tax_id, page_size, (page - 1) * page_size),
    )
    records = c.fetchall()
    conn.close()
    return records, total, page, total_pages


def get_image_record(image_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT id, tax_id, orig_path, seg_path FROM images WHERE id = ?",
        (image_id,),
    )
    record = c.fetchone()
    conn.close()
    return record


def delete_image_record(image_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM appearance_quality_cache WHERE image_id = ?", (image_id,))
    c.execute("DELETE FROM images WHERE id = ?", (image_id,))
    deleted = c.rowcount
    conn.commit()
    conn.close()
    return deleted > 0


def log_operation(
        action: str,
        tax_id=None,
        species="",
        variant="",
        image_id=None,
        item_count=1,
        details="",
        merge_window_seconds=0,
):
    """Persist a successful data operation; optionally merge adjacent batch imports."""
    now = datetime.now()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    if merge_window_seconds > 0:
        previous = c.execute(
            """
            SELECT id, created_at, item_count, action, tax_id
            FROM operation_log
            ORDER BY id DESC LIMIT 1
            """
        ).fetchone()
        if previous and previous[3] == action and previous[4] == tax_id:
            try:
                previous_time = datetime.fromisoformat(previous[1])
            except (TypeError, ValueError):
                previous_time = None
            if previous_time and now - previous_time <= timedelta(
                seconds=merge_window_seconds
            ):
                c.execute(
                    """
                    UPDATE operation_log
                    SET created_at = ?, item_count = ?, species = ?, variant = ?,
                        image_id = ?, details = ?
                    WHERE id = ?
                    """,
                    (
                        now.isoformat(timespec="seconds"),
                        int(previous[2]) + max(int(item_count), 1),
                        species,
                        variant,
                        image_id,
                        details,
                        previous[0],
                    ),
                )
                conn.commit()
                conn.close()
                return previous[0]

    c.execute(
        """
        INSERT INTO operation_log
            (created_at, action, tax_id, species, variant, image_id, item_count, details)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now.isoformat(timespec="seconds"), action, tax_id, species, variant,
            image_id, max(int(item_count), 1), details,
        ),
    )
    operation_id = c.lastrowid
    conn.commit()
    conn.close()
    return operation_id


def get_recent_operations(limit=20):
    limit = min(max(int(limit), 1), 100)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        SELECT id, created_at, action, tax_id, species, variant,
               image_id, item_count, details
        FROM operation_log
        ORDER BY created_at DESC, id DESC
        LIMIT ?
        """,
        (limit,),
    )
    records = c.fetchall()
    conn.close()
    return records


def get_database_overview():
    """Return lightweight database health and coverage statistics for the UI."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    taxonomy_count = c.execute("SELECT COUNT(*) FROM taxonomy").fetchone()[0]
    species_count = c.execute(
        "SELECT COUNT(DISTINCT species) FROM taxonomy"
    ).fetchone()[0]
    image_count = c.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    prototype_count = c.execute("SELECT COUNT(*) FROM prototypes").fetchone()[0]
    cluster_count = c.execute(
        "SELECT COUNT(*) FROM prototype_clusters"
    ).fetchone()[0]
    cluster_taxon_count = c.execute(
        "SELECT COUNT(DISTINCT tax_id) FROM prototype_clusters"
    ).fetchone()[0]
    distribution = c.execute(
        """
        SELECT taxonomy.id, taxonomy.species, taxonomy.variant,
               COUNT(images.id) AS image_count
        FROM taxonomy
        LEFT JOIN images ON images.tax_id = taxonomy.id
        GROUP BY taxonomy.id
        ORDER BY taxonomy.species COLLATE NOCASE,
                 taxonomy.variant COLLATE NOCASE,
                 taxonomy.id
        """
    ).fetchall()
    image_paths = c.execute("SELECT orig_path, seg_path FROM images").fetchall()
    conn.close()

    counts = [row[3] for row in distribution]
    missing_files = sum(
        not (os.path.exists(orig_path) and os.path.exists(seg_path))
        for orig_path, seg_path in image_paths
    )
    return {
        "taxonomy_count": taxonomy_count,
        "species_count": species_count,
        "image_count": image_count,
        "prototype_count": prototype_count,
        "cluster_count": cluster_count,
        "cluster_taxon_count": cluster_taxon_count,
        "taxa_without_prototypes": max(taxonomy_count - prototype_count, 0),
        "taxa_without_images": sum(count == 0 for count in counts),
        "missing_files": int(missing_files),
        "image_min_per_taxon": min(counts) if counts else 0,
        "image_max_per_taxon": max(counts) if counts else 0,
        "image_mean_per_taxon": (
            round(sum(counts) / len(counts), 2) if counts else 0.0
        ),
        "distribution": [
            {
                "id": row[0],
                "species": row[1],
                "variant": row[2],
                "image_count": row[3],
            }
            for row in distribution
        ],
    }
