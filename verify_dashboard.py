"""Verify dashboard navigation and stored score display after the official run."""
import pandas as pd
from streamlit.testing.v1 import AppTest

from pipeline import RESULTS


def main():
    dashboard = AppTest.from_file("app.py", default_timeout=45).run()
    pages = list(dashboard.sidebar.radio[0].options)
    if len(pages) != 6:
        raise AssertionError("Expected six sections")
    for page in pages:
        dashboard.sidebar.radio[0].set_value(page).run()
        if dashboard.exception:
            raise AssertionError((page, dashboard.exception))
        print(f"{page}: passed")
    dashboard.sidebar.radio[0].set_value("Failure risk").run()
    dashboard.selectbox[0].set_value("test").run()
    expected = pd.read_csv(RESULTS / "predictions.csv").iloc[0].score
    if dashboard.exception or abs(float(dashboard.metric[0].value) - expected) > .0000051:
        raise AssertionError("Dashboard did not reproduce the saved score")
    print("Saved test score matched display precision")


if __name__ == "__main__":
    main()
