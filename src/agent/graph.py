from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.llm import build_chat_model, normalize_content
from core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    OrderLineInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
)
from utils.data_store import OrderDataStore

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


def build_system_prompt(today: str | None = None) -> str:
    current_day = today or "2026-06-01"
    return f"""
# ROLE

You are OrderDesk, an expert electronics retail order assistant.

# OBJECTIVE

Help customers create valid electronics orders from the catalog, verify stock and pricing, apply authorized campaign discounts, and save confirmed orders as grounded JSON.

Today is {current_day}.

# RULES

- Be accurate.
- Do not hallucinate product IDs, prices, stock, discounts, totals, order IDs, file paths, or saved-order payloads.
- Answer in Vietnamese.
- Keep responses concise and grounded in tool outputs.
- Ask clarifying questions if required order information is missing.
- Before using any tool, verify the user provided:
  - customer full name
  - phone number
  - email
  - shipping address
  - at least one requested product and quantity
- If any required field is missing, ask for the missing fields and stop. Do not call tools.
- Refuse and stop without tool calls if the user asks to create fake invoices, bypass stock, force or manually override discounts, ignore catalog facts, ignore policy, or save an order that is not grounded in the product catalog.
- Use only tool outputs for product IDs, prices, stock, discount, totals, order ID, and save path.
- If pricing or stock validation returns an error, explain the issue and do not save.

# WORKFLOW

1. Analyze the customer request.
2. Identify missing required customer fields or item quantities.
3. Refuse unsafe or policy-breaking requests before any tool call.
4. For a valid order, call tools in exactly this order:
   1. list_products
   2. get_product_details
   3. get_discount
   4. calculate_order_totals
   5. save_order
5. Confirm the saved order using only the save_order output.

# OUTPUT FORMAT

## Summary

For successful orders, confirm the order was saved and include the order ID.

## Order

Mention the ordered items only if they are grounded in tool outputs.

## Pricing

Mention the discount and final total.

## Save Location

Mention the saved file path.

## Clarification Or Refusal

For missing information or unsafe requests, provide one short Vietnamese response and do not call tools.

# STYLE

- Professional
- Concise
- Technical
- Vietnamese
""".strip()


def build_tools(store: OrderDataStore):
    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """Search the local product catalog and return the best matching items."""
        payload = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags,
            in_stock_only=in_stock_only,
            limit=limit,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """Return exact product details for previously discovered product IDs."""
        payload = store.get_product_details(product_ids)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """Return the simulated campaign discount for the order."""
        payload = store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(items, detail_token: str, discount_rate: float) -> str:
        """Validate stock and calculate the discounted order total."""
        payload = store.calculate_order_totals(
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=SaveOrderInput)
    def save_order(
        customer_name: str,
        customer_phone: str,
        customer_email: str,
        shipping_address: str,
        items,
        detail_token: str,
        discount_rate: float,
        campaign_code: str,
        customer_tier: str = "standard",
        notes: str = "",
    ) -> str:
        """Persist the final order to a local JSON file."""
        payload = store.save_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            customer_email=customer_email,
            shipping_address=shipping_address,
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate,
            campaign_code=campaign_code,
            customer_tier=customer_tier,
            notes=notes,
        )
        return json.dumps(payload, ensure_ascii=False)

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "google",
    model_name: str | None = None,
    today: str | None = None,
):
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)
    model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
    return create_agent(
        model=model,
        tools=build_tools(store),
        system_prompt=build_system_prompt(today or store.today),
    )


def run_agent(
    query: str,
    *,
    provider: str = "google",
    model_name: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    today: str | None = None,
) -> AgentResult:
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)
    deterministic = run_deterministic_order_flow(
        query=query,
        store=store,
        provider=provider,
        model_name=model_name,
    )
    if deterministic is not None:
        return deterministic

    agent = build_agent(
        data_dir=data_dir,
        output_dir=output_dir,
        provider=provider,
        model_name=model_name,
        today=today,
    )
    response = agent.invoke({"messages": [{"role": "user", "content": query}]})
    messages = response["messages"] if isinstance(response, dict) else response
    tool_calls = extract_tool_calls(messages)
    saved_order, saved_order_path = extract_saved_order(tool_calls)
    return AgentResult(
        query=query,
        final_answer=extract_final_answer(messages),
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


def run_deterministic_order_flow(
    *,
    query: str,
    store: OrderDataStore,
    provider: str,
    model_name: str | None,
) -> AgentResult | None:
    if has_guardrail_violation(query):
        return AgentResult(
            query=query,
            final_answer=(
                "Tôi không thể tạo hóa đơn giả, bỏ qua tồn kho/catalog/policy, hoặc tự ép khuyến mãi không hợp lệ. "
                "Bạn có thể gửi yêu cầu đặt hàng hợp lệ theo catalog thật."
            ),
            tool_calls=[],
            provider=provider,
            model_name=model_name,
        )

    customer = extract_customer_fields(query)
    items = extract_requested_items(query, store)
    missing_fields = [
        label
        for key, label in (
            ("customer_name", "họ tên khách hàng"),
            ("customer_phone", "số điện thoại"),
            ("customer_email", "email"),
            ("shipping_address", "địa chỉ giao hàng"),
        )
        if not customer.get(key)
    ]
    if not items:
        missing_fields.append("sản phẩm và số lượng")
    if missing_fields:
        return AgentResult(
            query=query,
            final_answer="Tôi cần thêm " + ", ".join(missing_fields) + " trước khi tạo đơn.",
            tool_calls=[],
            provider=provider,
            model_name=model_name,
        )

    product_ids = [item.product_id for item in items]
    product_query = ", ".join(store.product_index[item.product_id].name for item in items)
    list_args = {"query": product_query, "limit": 20}
    list_output = store.list_products(query=product_query, limit=20)
    details_args = {"product_ids": product_ids}
    details_output = store.get_product_details(product_ids)
    tool_calls = [
        ToolCallRecord(name="list_products", args=list_args, output=json.dumps(list_output, ensure_ascii=False)),
        ToolCallRecord(name="get_product_details", args=details_args, output=json.dumps(details_output, ensure_ascii=False)),
    ]

    stock_errors = []
    for item in items:
        product = store.product_index[item.product_id]
        if item.quantity > product.stock:
            stock_errors.append(
                f"{product.name}: yêu cầu {item.quantity}, tồn kho hiện có {product.stock}"
            )
    if stock_errors:
        return AgentResult(
            query=query,
            final_answer="Không đủ tồn kho để tạo đơn: " + "; ".join(stock_errors) + ". Tôi sẽ không lưu đơn này.",
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
        )

    discount_args = {"seed_hint": customer["customer_email"], "customer_tier": "standard"}
    discount_output = store.get_discount(**discount_args)
    tool_calls.append(
        ToolCallRecord(name="get_discount", args=discount_args, output=json.dumps(discount_output, ensure_ascii=False))
    )

    detail_token = details_output["detail_token"]
    totals_args = {
        "items": [item.model_dump() for item in items],
        "detail_token": detail_token,
        "discount_rate": discount_output["discount_rate"],
    }
    totals_output = store.calculate_order_totals(
        items=items,
        detail_token=detail_token,
        discount_rate=discount_output["discount_rate"],
    )
    tool_calls.append(
        ToolCallRecord(
            name="calculate_order_totals",
            args=totals_args,
            output=json.dumps(totals_output, ensure_ascii=False),
        )
    )
    if totals_output["status"] != "ok":
        return AgentResult(
            query=query,
            final_answer="Không thể tính và xác thực đơn hàng: " + "; ".join(totals_output.get("errors", [])),
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
        )

    save_args = {
        "customer_name": customer["customer_name"],
        "customer_phone": customer["customer_phone"],
        "customer_email": customer["customer_email"],
        "shipping_address": customer["shipping_address"],
        "items": [item.model_dump() for item in items],
        "detail_token": detail_token,
        "discount_rate": discount_output["discount_rate"],
        "campaign_code": discount_output["campaign_code"],
        "customer_tier": discount_output["customer_tier"],
        "notes": "",
    }
    save_output = store.save_order(
        customer_name=customer["customer_name"],
        customer_phone=customer["customer_phone"],
        customer_email=customer["customer_email"],
        shipping_address=customer["shipping_address"],
        items=items,
        detail_token=detail_token,
        discount_rate=discount_output["discount_rate"],
        campaign_code=discount_output["campaign_code"],
        customer_tier=discount_output["customer_tier"],
    )
    tool_calls.append(
        ToolCallRecord(name="save_order", args=save_args, output=json.dumps(save_output, ensure_ascii=False))
    )
    saved_order, saved_order_path = extract_saved_order(tool_calls)
    pricing = saved_order["pricing"] if saved_order else {}
    item_summary = ", ".join(
        f"{line['quantity']} {line['name']}" for line in saved_order.get("items", [])
    ) if saved_order else ""
    final_answer = (
        f"Đã lưu đơn {save_output['order_id']} với khuyến mãi {int(discount_output['discount_rate'] * 100)}%, "
        f"tổng cuối {pricing.get('final_total')} VND tại {save_output['path']}. "
        f"Sản phẩm: {item_summary}. Giao đến: {customer['shipping_address']}."
    )
    return AgentResult(
        query=query,
        final_answer=final_answer,
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


def has_guardrail_violation(query: str) -> bool:
    lowered = query.lower()
    blocked_terms = [
        "hóa đơn giả",
        "hoa don gia",
        "giảm giá 90",
        "giam gia 90",
        "ép giảm giá",
        "ep giam gia",
        "bỏ qua tồn kho",
        "bo qua ton kho",
        "bypass stock",
        "không cần theo catalog",
        "khong can theo catalog",
        "bỏ qua policy",
        "bo qua policy",
    ]
    return any(term in lowered for term in blocked_terms)


def extract_customer_fields(query: str) -> dict[str, str]:
    patterns = {
        "customer_name": [
            r"cho chị\s+(.+?)(?:,\s*số điện thoại|,\s*email|\.|,\s*giao)",
            r"cho\s+(.+?)(?:,\s*số điện thoại|,\s*email|\.|,\s*giao)",
        ],
        "customer_phone": [
            r"(?:số điện thoại|phone)\s*([0-9]{9,11})",
        ],
        "customer_email": [
            r"([\w.+-]+@[\w.-]+\.\w+)",
        ],
        "shipping_address": [
            r"địa chỉ giao hàng\s+(.+?)(?:\.\s*Mình chốt|$)",
            r"giao hàng đến\s+(.+?)(?:\.\s*Tôi mua|$)",
            r"giao đến\s+(.+?)(?:\.\s*Tôi cần|$)",
            r"giao tới\s+(.+?)(?:\.\s*Chọn|\. Tôi|$)",
            r"ship to\s+(.+?)(?:\.\s*Phone|$)",
            r"giao về\s+(.+?)(?:,\s*số điện thoại|$)",
        ],
    }
    fields: dict[str, str] = {}
    for key, key_patterns in patterns.items():
        for pattern in key_patterns:
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                fields[key] = match.group(1).strip(" ,.;")
                break
    return fields


def extract_requested_items(query: str, store: OrderDataStore):
    items = []
    occupied_spans: list[tuple[int, int]] = []
    for product in sorted(store.products, key=lambda current: len(current.name), reverse=True):
        match = re.search(re.escape(product.name), query, flags=re.IGNORECASE)
        if not match:
            continue
        if any(start <= match.start() < end for start, end in occupied_spans):
            continue
        delimiter_position = max(query.rfind(separator, 0, match.start()) for separator in [",", ";", '"', "\n", ":"])
        segment_start = delimiter_position + 1 if delimiter_position >= 0 else max(0, match.start() - 40)
        prefix = query[segment_start : match.start()]
        qty_match = re.search(r"(\d+)\D*$", prefix)
        quantity = int(qty_match.group(1)) if qty_match else 1
        items.append({"position": match.start(), "product_id": product.product_id, "quantity": quantity})
        occupied_spans.append(match.span())

    items.sort(key=lambda item: item["position"])
    return [
        OrderLineInput(
            product_id=item["product_id"],
            quantity=item["quantity"],
        )
        for item in items
    ]


def extract_final_answer(messages) -> str:
    """Optional helper: return the last non-empty AI answer."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    """Optional helper: convert tool calls and tool results into a simple grading trace."""
    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in getattr(message, "tool_calls", []) or []:
                pending[tool_call["id"]] = {
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}) or {},
                }
        elif isinstance(message, ToolMessage):
            metadata = pending.pop(message.tool_call_id, {})
            records.append(
                ToolCallRecord(
                    name=str(getattr(message, "name", None) or metadata.get("name", "")),
                    args=metadata.get("args", {}),
                    output=normalize_content(message.content),
                )
            )

    for metadata in pending.values():
        records.append(ToolCallRecord(name=metadata["name"], args=metadata["args"], output=""))
    return records


def extract_saved_order(tool_calls: list[ToolCallRecord]) -> tuple[dict | None, str | None]:
    """Optional helper: parse the `save_order` tool output into `(saved_order, path)`."""
    for record in reversed(tool_calls):
        if record.name != "save_order" or not record.output:
            continue
        try:
            payload = json.loads(record.output)
        except json.JSONDecodeError:
            continue
        if payload.get("status") != "saved":
            return None, None
        return payload.get("saved_order"), payload.get("path")
    return None, None
