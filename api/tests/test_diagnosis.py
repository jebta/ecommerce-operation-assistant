from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.db.session import SessionLocal
from app.models import Product
from app.services.diagnosis import generate_product_diagnosis


def test_generate_product_diagnosis():
    with SessionLocal() as db:
        statement = (
            select(Product)
            .where(Product.id == 1)
            .options(selectinload(Product.competitors))
        )
        product = db.scalars(statement).first()
        diagnosis_payload = generate_product_diagnosis(product)
        print(diagnosis_payload.get("positioning"))
        assert diagnosis_payload is not None