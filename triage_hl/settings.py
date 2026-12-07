from .model import TRIAGEConfig


def current_data_config(**overrides) -> TRIAGEConfig:
    """Model and feature settings."""
    cfg = TRIAGEConfig(
        project_root="...",
        d_res_in=1309,
        d_model=128,
        batch_size=16,
        num_workers=8,
        topk=16,
        topm=64,
        pair_fourpack_dir="...",
        site_global_dir="...",
        site_homo_dir="...",
        site_hetero_dir="...",
        run_dir="...",
        use_pair_pssm=True,
        use_pair_dssp_ss=True,
        use_pair_dssp_rsa=True,
        use_site_pssm=True,
        use_site_dssp_ss=True,
        use_site_dssp_rsa=True,
        use_esm=True,
        pair_esm_dir="...",
        site_esm_dir="...",
        use_coords_geometry=True,
        pair_rsa_available_rate=1.0,
        site_pssm_available_rate=0.9239130434782609,
        site_rsa_available_rate=1.0,
        val_fraction=0.10,
        test_fraction=0.10,
        max_pair_len=512,
        max_site_len=768,
        l1_lr=1e-4,
        l1_warmup_epochs=2,
        l1_scheduler_epochs=80,
        l1_min_lr_factor=0.30,
        epochs_l1_graphrbf=80,
        patience_l1_graphrbf=16,
        l1_batch_size=32,
        l1_num_workers=12,
        l1_pos_weight_cap=10.0,
        w_l1_rank=0.10,
        l1_rank_margin=0.20,
        l1_score_w_auc=0.35,
        l1_score_w_auprc=0.30,
        l1_score_w_mcc=0.20,
        l1_score_w_f1=0.15,
        l1_single_chain_mode=True,
        use_l1_raw_skip=True,
        l1_raw_skip_alpha=0.70,
        use_l1_multiscale_head=True,
        l1_multiscale_channels=64,
        l1_multiscale_delta_init=0.05,
        use_l1_geom_adapter=True,
        l1_geom_alpha=0.18,
        use_l1_geom_early=False,
        l1_geom_early_alpha=0.25,
        l1_threshold_beta=1.20,
        pp_root="...",
        pp_esm_dir="...",
        rbp400_root="...",
        rbp400_id_list="...",
        rbp400_esm_dir="...",
    )
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise KeyError(f"Unknown TRIAGEConfig field: {key}")
        setattr(cfg, key, value)
    return cfg


def dualsurface_formal_config(**overrides) -> TRIAGEConfig:
    """Model and feature settings."""
    cfg = current_data_config(
        dualsurface_root="...",
        dualsurface_esm_dir="...",
        batch_size=8,
        num_workers=0,
        lr=2e-5,
        epochs_dualsurface_pretrain=30,
        patience_dualsurface_pretrain=5,
        dualsurface_max_len=1024,
    )
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise KeyError(f"Unknown TRIAGEConfig field: {key}")
        setattr(cfg, key, value)
    return cfg


def topk_engineering_data_config(**overrides) -> TRIAGEConfig:
    """Model and feature settings."""
    cfg = current_data_config(
        pair_fourpack_dir="...",
        site_global_dir="...",
        site_homo_dir="...",
        site_hetero_dir="...",
        pair_esm_dir="...",
        site_esm_dir="...",
        run_dir="...",
        use_pair_pssm=True,
        use_pair_dssp_ss=True,
        use_pair_dssp_rsa=False,
        use_site_pssm=True,
        use_site_dssp_ss=True,
        use_site_dssp_rsa=True,
        use_coords_geometry=True,
        pair_rsa_available_rate=0.0145513338722716,
        site_pssm_available_rate=0.9239130434782609,
        site_rsa_available_rate=1.0,
        val_fraction=0.10,
        max_pair_len=512,
        max_site_len=768,
    )
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise KeyError(f"Unknown TRIAGEConfig field: {key}")
        setattr(cfg, key, value)
    return cfg


def feature_spec(cfg: TRIAGEConfig) -> dict:
    return {
        "external_annotation_input": False,
        "pair": {
            "sequence_embedding": True,
            "pssm": bool(cfg.use_pair_pssm),
            "dssp_ss": bool(cfg.use_pair_dssp_ss),
            "dssp_rsa": bool(cfg.use_pair_dssp_rsa),
            "dssp_rsa_available_rate": float(cfg.pair_rsa_available_rate),
        },
        "site_struct": {
            "sequence_embedding": True,
            "pssm": bool(cfg.use_site_pssm),
            "pssm_available_rate": float(cfg.site_pssm_available_rate),
            "dssp_ss": bool(cfg.use_site_dssp_ss),
            "dssp_rsa": bool(cfg.use_site_dssp_rsa),
            "dssp_rsa_available_rate": float(cfg.site_rsa_available_rate),
            "coords_geometry": bool(cfg.use_coords_geometry),
        },
    }
