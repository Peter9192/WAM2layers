---
file_format: mystnb
kernelspec:
  name: python3
---

# Write a config file

Fill in the settings, and copy the config file on the right. Each setting shows the start
of its explanation; "more" goes to the full explanation in [](config.md). The form only
writes the settings that differ from their default.

The form is made from the `Config` class each time the documentation is built, so it
always has the settings of this version. It checks what it can see in each setting:
types, choices, ranges and the form of dates. Checks that compare settings, such as
whether the tracking ends after it starts, happen when WAM2layers reads the file.

```{code-cell} python
:tags: [remove-input]
import json

from IPython.display import HTML

from wam2layers.config import Config

schema = json.dumps(Config.model_json_schema()).replace("</", "<\\/")
HTML(
    '<link rel="stylesheet" href="../_static/config_form.css">'
    '<div id="config-form"></div>'
    f"<script>window.WAM2LAYERS_SCHEMA = {schema};</script>"
    '<script src="../_static/config_form.js"></script>'
)
```
