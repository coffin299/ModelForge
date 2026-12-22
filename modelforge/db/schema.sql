-- ModelForge 画像生成用スキーマ。本体ファイルは保存しない。
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS generation_providers (
    provider_id TEXT PRIMARY KEY,
    provider_type TEXT NOT NULL,
    base_url TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    capabilities_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS generation_models (
    model_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    model_type TEXT NOT NULL,
    architecture TEXT NOT NULL DEFAULT 'unknown',
    file_path TEXT NOT NULL,
    file_size INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT,
    base_model TEXT NOT NULL DEFAULT 'unknown',
    provider_compatibility_json TEXT NOT NULL DEFAULT '[]',
    metadata_status TEXT NOT NULL DEFAULT 'unverified'
);

CREATE TABLE IF NOT EXISTS generation_jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL,
    provider_id TEXT,
    status TEXT NOT NULL,
    request_json TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS generation_results (
    result_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    image_path TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    approved INTEGER,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES generation_jobs(job_id)
);

CREATE TABLE IF NOT EXISTS generation_settings (
    settings_id TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prompt_templates (
    template_id TEXT PRIMARY KEY,
    version TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prompt_history (
    history_id TEXT PRIMARY KEY,
    user_input TEXT NOT NULL,
    composed_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_providers (
    provider_id TEXT PRIMARY KEY,
    provider_type TEXT NOT NULL,
    base_url TEXT,
    model_path TEXT,
    status TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS characters (
    character_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS character_profiles (
    character_id TEXT PRIMARY KEY,
    profile_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (character_id) REFERENCES characters(character_id)
);

CREATE TABLE IF NOT EXISTS character_references (
    reference_id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    image_path TEXT NOT NULL,
    view_id TEXT,
    approved INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (character_id) REFERENCES characters(character_id)
);

CREATE TABLE IF NOT EXISTS character_identity_locks (
    character_id TEXT PRIMARY KEY,
    locks_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (character_id) REFERENCES characters(character_id)
);

CREATE TABLE IF NOT EXISTS loras (
    lora_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    sha256 TEXT,
    base_model TEXT NOT NULL DEFAULT 'unknown',
    architecture TEXT NOT NULL DEFAULT 'unknown',
    trigger_words_json TEXT NOT NULL DEFAULT '[]',
    license_json TEXT NOT NULL DEFAULT '{}',
    source TEXT,
    default_weight REAL NOT NULL DEFAULT 1.0,
    metadata_status TEXT NOT NULL DEFAULT 'unverified'
);

CREATE TABLE IF NOT EXISTS lora_bindings (
    binding_id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    lora_id TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    enabled INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (character_id) REFERENCES characters(character_id),
    FOREIGN KEY (lora_id) REFERENCES loras(lora_id)
);

CREATE TABLE IF NOT EXISTS lora_training_datasets (
    dataset_id TEXT PRIMARY KEY,
    character_id TEXT,
    dataset_path TEXT NOT NULL,
    report_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lora_training_jobs (
    job_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    status TEXT NOT NULL,
    params_json TEXT NOT NULL,
    output_lora_id TEXT,
    log_path TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS multiview_sessions (
    session_id TEXT PRIMARY KEY,
    character_id TEXT,
    status TEXT NOT NULL,
    plan_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS multiview_results (
    result_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    view_id TEXT NOT NULL,
    image_path TEXT,
    validation_json TEXT,
    approved INTEGER,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES multiview_sessions(session_id)
);

CREATE TABLE IF NOT EXISTS threed_jobs (
    job_id TEXT PRIMARY KEY,
    character_id TEXT,
    provider_id TEXT NOT NULL,
    model_id TEXT,
    reference_set_id TEXT,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    input_json TEXT NOT NULL,
    params_json TEXT NOT NULL,
    output_artifact_ids_json TEXT NOT NULL DEFAULT '[]',
    model_revision TEXT,
    license_json TEXT NOT NULL DEFAULT '{}',
    review_status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT,
    started_at TEXT,
    completed_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS threed_artifacts (
    artifact_id TEXT PRIMARY KEY,
    character_id TEXT,
    generation_job_id TEXT,
    artifact_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    source_artifact_id TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS blender_projects (
    project_id TEXT PRIMARY KEY,
    character_id TEXT,
    blend_path TEXT NOT NULL,
    source_artifact_id TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
