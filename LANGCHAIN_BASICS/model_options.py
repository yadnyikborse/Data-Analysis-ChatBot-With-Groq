def build_model_options(models: list) -> dict[str, str]:
    available_models: dict[str, str] = {}

    for model in models:
        model_id = model.id
        if (
            not model.active
            or "text" not in (model.input_modalities or [])
            or "text" not in (model.output_modalities or [])
            or "temperature" not in (model.supported_sampling_parameters or [])
            or "guard" in model_id.lower()
            or model_id in available_models.values()
        ):
            continue

        display_name = model.name or model_id
        if display_name in available_models:
            if available_models[display_name] == model_id:
                continue
            display_name = f"{display_name} ({model_id})"

        while display_name in available_models:
            display_name = f"{display_name} ({model_id})"
        available_models[display_name] = model_id

    return available_models
