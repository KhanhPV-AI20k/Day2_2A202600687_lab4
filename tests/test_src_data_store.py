from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for path in (ROOT_DIR, SRC_DIR):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)

from src.core.schemas import OrderLineInput
from src.utils.data_store import OrderDataStore


def test_src_data_store_saves_expected_order(tmp_path: Path) -> None:
    store = OrderDataStore(ROOT_DIR / "data", tmp_path, today="2026-06-01")
    detail_token = store.build_detail_token(["LT-001", "MS-001", "MN-002"])

    result = store.save_order(
        customer_name="Nguyễn Lan Anh",
        customer_phone="0901234567",
        customer_email="lananh@example.com",
        shipping_address="18 Nguyễn Huệ, Quận 1, TP.HCM",
        items=[
            OrderLineInput(product_id="LT-001", quantity=1),
            OrderLineInput(product_id="MS-001", quantity=2),
            OrderLineInput(product_id="MN-002", quantity=1),
        ],
        detail_token=detail_token,
        discount_rate=0.1,
        campaign_code="FLASH-10",
    )

    expected = json.loads(
        (ROOT_DIR / "data" / "expected_orders" / "gaming_bundle_exact_match.json").read_text(encoding="utf-8")
    )
    saved_path = Path(result["path"])

    assert result["status"] == "saved"
    assert saved_path.exists()
    assert json.loads(saved_path.read_text(encoding="utf-8")) == result["saved_order"]
    assert result["saved_order"]["order_id"] == expected["order_id"]
    assert result["saved_order"]["pricing"] == expected["pricing"]
    assert result["saved_order"]["items"] == expected["items"]
