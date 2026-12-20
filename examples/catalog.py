#!/usr/bin/env python3
"""catalog: a product catalog you can search by meaning, built on minidb.

    python catalog.py init                                   # create catalog.db with sample products
    python catalog.py search "something to keep my coffee hot"
    python catalog.py search "gift for a gardener" --max-price 30 --in-stock
    python catalog.py similar KT-1001                        # products like this one
    python catalog.py show KT-1001                           # one product, exactly as stored
    python catalog.py add OF-2009 "Desk lamp" "LED lamp with dimmer and USB port" office 34.90 --stock 12
    python catalog.py price OF-2009 29.90
    python catalog.py sql "SELECT category, count(*), sum(stock) FROM products GROUP BY category"
    python catalog.py                                        # interactive search

minidb turns name and description into a vector by itself (a generated column with embed()),
so search needs no AI service. The model only decides which products match. Prices and stock
are shown exactly as stored: whole cents in an INTEGER column, never passed through a model.

Needs pyminidb and the minidb program (MINIDB_BIN or `minidb` on the PATH).
"""
import argparse
import os
import re
import sys
from decimal import Decimal, InvalidOperation

import pyminidb

SAMPLE = [
    # sku, name, description, category, price, stock
    ("KT-1001", "Thermos flask", "Stainless steel vacuum bottle, keeps drinks hot for 12 hours and cold for 24", "kitchen", "24.90", 40),
    ("KT-1002", "Espresso maker", "Stovetop moka pot for six cups of strong Italian coffee", "kitchen", "32.50", 15),
    ("KT-1003", "Insulated travel mug", "Leak-proof mug for coffee or tea on the way to work", "kitchen", "18.00", 0),
    ("KT-1004", "Chef's knife", "20 cm forged steel knife for chopping vegetables and meat", "kitchen", "59.00", 8),
    ("KT-1005", "Cast iron pan", "Heavy frying pan that holds heat, for steaks and crispy potatoes", "kitchen", "44.90", 12),
    ("KT-1006", "Electric kettle", "Boils one litre of water in three minutes, with temperature control for tea", "kitchen", "39.90", 22),
    ("KT-1007", "Spice rack", "Wall-mounted rack with 16 glass jars for herbs and spices", "kitchen", "27.00", 5),
    ("OD-3001", "Two-person tent", "Lightweight waterproof tent for hiking and camping trips", "outdoor", "149.00", 6),
    ("OD-3002", "Sleeping bag", "Down sleeping bag, warm down to minus five degrees", "outdoor", "119.00", 9),
    ("OD-3003", "Headlamp", "Rechargeable LED head torch, 300 lumen, for night walks and camping", "outdoor", "29.90", 31),
    ("OD-3004", "Hiking backpack", "40 litre backpack with rain cover and padded hip belt", "outdoor", "89.00", 14),
    ("OD-3005", "Camping stove", "Compact gas burner to cook meals and boil water outdoors", "outdoor", "45.00", 0),
    ("OD-3006", "Water filter", "Pocket filter that makes stream water safe to drink", "outdoor", "34.90", 20),
    ("OF-2001", "Ergonomic office chair", "Adjustable chair with lumbar support for long hours at the desk", "office", "249.00", 4),
    ("OF-2002", "Standing desk", "Electric height-adjustable desk, sit or stand while working", "office", "399.00", 3),
    ("OF-2003", "Noise-cancelling headphones", "Wireless headphones that block out office noise for focused work", "office", "179.00", 11),
    ("OF-2004", "Notebook set", "Three dotted A5 notebooks for notes, sketches and planning", "office", "12.90", 75),
    ("OF-2005", "Fountain pen", "Steel nib fountain pen with ink cartridges, a classic gift", "office", "39.00", 18),
    ("OF-2006", "Monitor arm", "Clamp-on arm that holds a screen at eye level", "office", "69.00", 7),
    ("EL-4001", "Wireless charger", "Charging pad for phones and earbuds, no cable needed", "electronics", "25.00", 50),
    ("EL-4002", "Power bank", "20000 mAh battery pack that charges a phone four times on the go", "electronics", "39.90", 26),
    ("EL-4003", "Bluetooth speaker", "Small waterproof speaker for music at the beach or in the shower", "electronics", "59.90", 13),
    ("EL-4004", "Smart plug", "Switch lamps and appliances on and off from your phone or on a schedule", "electronics", "14.90", 60),
    ("EL-4005", "E-book reader", "Glare-free screen for reading books in sunlight, weeks of battery", "electronics", "129.00", 9),
    ("GD-5001", "Garden hose", "25 metre flexible hose with spray nozzle for watering plants", "garden", "36.00", 17),
    ("GD-5002", "Pruning shears", "Sharp bypass secateurs for cutting branches and roses", "garden", "22.50", 23),
    ("GD-5003", "Seed starter kit", "Trays, soil pellets and a lid to grow tomatoes and herbs from seed", "garden", "19.90", 30),
    ("GD-5004", "Gardening gloves", "Thorn-proof leather gloves for weeding and planting", "garden", "15.00", 44),
    ("GD-5005", "Compost bin", "300 litre bin that turns kitchen scraps into fertile soil", "garden", "79.00", 2),
    ("GD-5006", "Bird feeder", "Hanging feeder that brings songbirds to your garden in winter", "garden", "21.00", 0),
    ("SP-6001", "Yoga mat", "Non-slip 6 mm mat for yoga, stretching and home workouts", "sports", "29.00", 35),
    ("SP-6002", "Running shoes", "Cushioned shoes for road running and long distances", "sports", "119.90", 10),
    ("SP-6003", "Adjustable dumbbells", "Pair of dumbbells from 2 to 20 kg for strength training at home", "sports", "189.00", 5),
    ("SP-6004", "Bike lights", "Front and rear LED lights, USB rechargeable, for cycling in the dark", "sports", "27.90", 28),
    ("SP-6005", "Water bottle", "BPA-free sports bottle, 750 ml, fits in bike holders", "sports", "11.50", 80),
    ("SP-6006", "Foam roller", "Massage roller to loosen sore muscles after training", "sports", "22.00", 19),
]

SKU = re.compile(r"^[A-Za-z]{2}-\d{4}$")


# ---------------------------------------------------------------- money: exact, in cents

def to_cents(price: str) -> int:
    try:
        value = Decimal(price.replace(",", "."))
    except InvalidOperation:
        raise SystemExit(f"not a price: {price!r}") from None
    cents = value * 100
    if cents != cents.to_integral_value() or value < 0:
        raise SystemExit(f"a price needs at most two decimals and can't be negative: {price!r}")
    return int(cents)


def money(cents: int) -> str:
    return f"€{cents // 100:,}.{cents % 100:02d}"


# ---------------------------------------------------------------- database

def open_db(path: str) -> pyminidb.Database:
    try:
        return pyminidb.Database(path)
    except pyminidb.InterfaceError as e:
        raise SystemExit(str(e)) from None


def init(db: pyminidb.Database, force: bool) -> None:
    if "products" in db.tables():
        if not force:
            raise SystemExit("catalog already exists (use --force to start over)")
        db.execute("DROP TABLE products")
    with db.transaction():
        db.execute("""
            CREATE TABLE products (
                id          INTEGER PRIMARY KEY,
                sku         TEXT NOT NULL UNIQUE,
                name        TEXT NOT NULL,
                description TEXT NOT NULL,
                category    TEXT NOT NULL,
                price_cents INTEGER NOT NULL CHECK (price_cents >= 0),
                stock       INTEGER NOT NULL DEFAULT 0,
                emb VECTOR(384) GENERATED ALWAYS AS (embed(name || '. ' || description)) STORED
            )""")
        db.execute("CREATE INDEX products_category ON products (category)")
        db.executemany(
            "INSERT INTO products (sku, name, description, category, price_cents, stock) VALUES (?, ?, ?, ?, ?, ?)",
            [(sku, name, desc, cat, to_cents(price), stock) for sku, name, desc, cat, price, stock in SAMPLE])
    db.execute("CREATE VECTOR INDEX products_emb ON products (emb) METRIC cosine")
    print(f"created the catalog with {len(SAMPLE)} products")


def require_catalog(db: pyminidb.Database) -> None:
    if "products" not in db.tables():
        raise SystemExit("no catalog yet: run `python catalog.py init` first")


COLUMNS = "sku, name, category, price_cents, stock"


def search(db, query: str, k: int, max_price: str | None, category: str | None, in_stock: bool):
    """By SKU if the query is one (exact), otherwise by meaning, with exact SQL filters."""
    if SKU.match(query.strip()):
        return db.query(f"SELECT {COLUMNS}, 1.0 AS match FROM products WHERE sku = ?", [query.strip().upper()])
    where, params = [], [query]
    if max_price is not None:
        where.append("price_cents <= ?")
        params.append(to_cents(max_price))
    if category:
        where.append("category = ?")
        params.append(category)
    if in_stock:
        where.append("stock > 0")
    sql = (f"SELECT {COLUMNS}, 1 - vec_distance_cosine(emb, embed(?)) AS match FROM products"
           + (" WHERE " + " AND ".join(where) if where else "")
           + f" ORDER BY match DESC LIMIT {int(k)}")
    return db.query(sql, params)


def similar(db, sku: str, k: int):
    row = db.execute("SELECT emb FROM products WHERE sku = ?", [sku.upper()]).first()
    if row is None:
        raise SystemExit(f"no product {sku}")
    return db.query(f"SELECT {COLUMNS}, 1 - vec_distance_cosine(emb, ?) AS match FROM products "
                    f"WHERE sku <> ? ORDER BY match DESC LIMIT {int(k)}", [row["emb"], sku.upper()])


def print_products(rows, min_match: float = 0.0) -> None:
    weak = [r for r in rows if r["match"] < min_match]
    rows = [r for r in rows if r["match"] >= min_match]
    if not rows:
        print("nothing found" + (f" (only weak matches below {min_match:.0%})" if weak else ""))
        return
    name_w = max(len(r["name"]) for r in rows)
    cat_w = max(len(r["category"]) for r in rows)
    for r in rows:
        stock = f"{r['stock']} in stock" if r["stock"] else "sold out"
        print(f"  {r['sku']}  {r['name']:<{name_w}}  {r['category']:<{cat_w}}  {money(r['price_cents']):>10}"
              f"  {stock:<12}  match {r['match']:.0%}")
    if weak:
        print(f"  ({len(weak)} weaker matches below {min_match:.0%} not shown; see --min-match)")


def show(db, sku: str) -> None:
    row = db.execute("SELECT id, sku, name, description, category, price_cents, stock FROM products WHERE sku = ?",
                     [sku.upper()]).first()
    if row is None:
        raise SystemExit(f"no product {sku}")
    for key in row.keys():
        value = money(row[key]) + f"  ({row[key]} cents)" if key == "price_cents" else row[key]
        print(f"  {key:<12} {value}")


def run_sql(db, sql: str) -> None:
    result = db.execute(sql)
    if not result.columns:
        print(f"{result.changes} rows changed")
        return
    rows = [[("<vector>" if isinstance(v, list) else str(v)) for v in r] for r in result.rows]
    widths = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c) for i, c in enumerate(result.columns)]
    print("  " + "  ".join(c.ljust(w) for c, w in zip(result.columns, widths)))
    for r in rows:
        print("  " + "  ".join(v.ljust(w) for v, w in zip(r, widths)))


def interactive(db) -> None:
    print("Search the catalog by meaning or SKU. Empty line to quit.")
    while True:
        try:
            query = input("search> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not query:
            return
        print_products(search(db, query, 5, None, None, False), 0.25)


# ---------------------------------------------------------------- command line

def main() -> None:
    p = argparse.ArgumentParser(description="A product catalog you can search by meaning (minidb).")
    p.add_argument("--db", default=os.environ.get("CATALOG_DB", "catalog.db"), help="database file")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("init", help="create the catalog with sample products")
    s.add_argument("--force", action="store_true", help="replace an existing catalog")
    s = sub.add_parser("search", help="find products by meaning (or by SKU)")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5, help="number of results")
    s.add_argument("--max-price", help="e.g. 30 or 29.90")
    s.add_argument("--category")
    s.add_argument("--in-stock", action="store_true")
    s.add_argument("--min-match", type=float, default=0.25, help="hide matches below this (0 to 1)")
    s = sub.add_parser("similar", help="products similar to one product")
    s.add_argument("sku")
    s.add_argument("-k", type=int, default=5)
    s = sub.add_parser("show", help="one product, exactly as stored")
    s.add_argument("sku")
    s = sub.add_parser("add", help="add a product")
    for name in ("sku", "name", "description", "category", "price"):
        s.add_argument(name)
    s.add_argument("--stock", type=int, default=0)
    s = sub.add_parser("price", help="change a price")
    s.add_argument("sku")
    s.add_argument("price")
    s = sub.add_parser("sql", help="run any SQL statement")
    s.add_argument("statement")
    args = p.parse_args()

    with open_db(args.db) as db:
        try:
            if args.cmd == "init":
                init(db, args.force)
                return
            require_catalog(db)
            if args.cmd is None:
                interactive(db)
            elif args.cmd == "search":
                print_products(search(db, args.query, args.k, args.max_price, args.category, args.in_stock),
                               args.min_match)
            elif args.cmd == "similar":
                print_products(similar(db, args.sku, args.k))
            elif args.cmd == "show":
                show(db, args.sku)
            elif args.cmd == "add":
                if not SKU.match(args.sku):
                    raise SystemExit("a SKU looks like AB-1234")
                db.execute("INSERT INTO products (sku, name, description, category, price_cents, stock) "
                           "VALUES (?, ?, ?, ?, ?, ?)",
                           [args.sku.upper(), args.name, args.description, args.category, to_cents(args.price),
                            args.stock])
                print(f"added {args.sku.upper()}")
            elif args.cmd == "price":
                changed = db.execute("UPDATE products SET price_cents = ? WHERE sku = ?",
                                     [to_cents(args.price), args.sku.upper()]).changes
                print(f"{args.sku.upper()} now costs {money(to_cents(args.price))}" if changed else f"no product {args.sku}")
            elif args.cmd == "sql":
                run_sql(db, args.statement)
        except pyminidb.IntegrityError as e:
            raise SystemExit(f"not saved: {e}") from None
        except pyminidb.DatabaseError as e:
            raise SystemExit(f"error: {e}") from None


if __name__ == "__main__":
    sys.exit(main())
