import pytest
from browser import open_browser


@pytest.fixture(scope="session")
def browser():
    with open_browser(viewport={"width": 1280, "height": 800}) as context:
        yield context


@pytest.fixture
def page(browser):
    """A new tab, where every error in the console makes the test fail."""
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    yield page
    page.close()
    assert not errors
