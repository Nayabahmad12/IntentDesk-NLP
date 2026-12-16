import os
from pathlib import Path
from tempfile import TemporaryDirectory
from streamlit.testing.v1 import AppTest

with TemporaryDirectory() as folder:
    os.environ["INTENTDESK_DB"] = str(Path(folder) / "test.sqlite")
    from routing import history, report
    app = AppTest.from_file("app.py", default_timeout=45).run()
    assert not app.exception
    for message, team in [
        ("xyzxyz", "Unknown"),
        ("My card was charged twice today", "Billing"),
        ("Please reset my password", "Account"),
        ("Can you track my package?", "Delivery"),
        ("I want a refund please", "Returns"),
    ]:
        app.text_area[0].set_value(message)
        app.button[0].click().run()
        assert not app.exception and history().department.iloc[0] == team
    app.text_area[0].set_value("   ")
    app.button[0].click().run()
    assert app.warning and len(history()) == 5
    app.file_uploader[0].upload("test.csv", Path("sample.csv").read_bytes(), "text/csv").run()
    app.button[1].click().run()
    assert not app.exception and len(history()) == 9
    assert app.table[0].value.values.sum() == 48
    assert len(report(history()).splitlines()) == 10
    fresh = AppTest.from_file("app.py", default_timeout=45).run()
    assert fresh.metric[0].value == "9"
    fresh.selectbox[0].select("Manual review").run()
    assert set(fresh.dataframe[0].value.queue) == {"Manual review"}
    fresh.file_uploader[0].upload("bad.csv", b"other\nabc", "text/csv").run()
    assert fresh.error and len(history()) == 9
    print("All checks passed")
