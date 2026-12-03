from pathlib import Path

import multi_provider_ai_backend


def test_main_package_can_be_imported() -> None:
    assert multi_provider_ai_backend.__name__ == "multi_provider_ai_backend"


def test_package_uses_src_layout() -> None:
    package_path = Path(multi_provider_ai_backend.__file__).resolve()
    assert package_path.parent.name == "multi_provider_ai_backend"
    assert package_path.parent.parent.name == "src"
