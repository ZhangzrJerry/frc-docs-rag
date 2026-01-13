from docutils.core import publish_string
import os

def rst_to_text(rst_content):
    try:
        # Convert RST to plain text
        # settings_overrides={'report_level': 5} suppresses warnings
        text = publish_string(
            rst_content, 
            writer_name='pseudoxml', 
            settings_overrides={'report_level': 5, 'input_encoding': 'unicode'}
        ).decode('utf-8')
        return text
    except Exception as e:
        print(f"Error converting: {e}")
        return rst_content

# Test with a dummy RST string
rst_example = """
Title
=====

Subtitle
--------

This is a **bold** text.
And a link: `Link <http://example.com>`_.

* Item 1
* Item 2
"""

if __name__ == "__main__":
    print(rst_to_text(rst_example))
