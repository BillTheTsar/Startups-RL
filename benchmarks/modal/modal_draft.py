"""Review-only Modal definition. Importing this file never imports the Modal SDK.

There is deliberately no launcher, local entrypoint, deployment or data upload.
Wren must complete the integration checklist before replacing the launch guard.
"""

from pathlib import Path

if __package__:
    from .preflight import BLOCKERS, prepare, read_json
else:
    from preflight import BLOCKERS, prepare, read_json


def define_app(manifest_path, bundle, output):
    """Fail before SDK import, image construction, authentication or billing."""
    prepare(read_json(manifest_path), bundle, output)
    raise RuntimeError("Draft cannot launch: " + " ".join(BLOCKERS))


def image_recipe(plan, reviewed_source_files):
    """Unexecuted integration reference: pure source files only, no private data.

    Do not call until authorized separately. Image construction is not offline
    validation. Use a separate private input transport after this is integrated.
    """
    import modal

    dependencies = plan["dependencies"]
    image = (
        modal.Image.debian_slim(python_version=dependencies["python"])
        .pip_install(f"numpy=={dependencies['numpy']}")
        .pip_install(f"torch=={dependencies['torch']}", index_url=dependencies["torch_index"])
    )
    # Explicit file list avoids uploading .git, credentials, archives or weights.
    for local_path, relative_path in reviewed_source_files:
        path = Path(relative_path)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
            raise ValueError("recipe accepts reviewed relative Python source files only")
        image = image.add_local_file(local_path, f"/input/source/{path.as_posix()}")
    return image


def function_recipe(plan, image):
    """Unexecuted definition; the worker also refuses to start training."""
    import modal

    app = modal.App("startups-benchmark-draft", include_source=False)

    @app.function(image=image, **plan["function_options"])
    def run_once():
        # Do not silently omit relocation, tree cancellation or result retrieval.
        raise RuntimeError("Integrate the worker contract in README.md before running")

    return app, run_once


if __name__ == "__main__":
    raise SystemExit("Offline draft only. Use preflight.py plan or the offline tests; no Modal launcher exists.")
