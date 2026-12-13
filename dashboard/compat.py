"""Streamlit version compatibility. `width="stretch"` replaced `use_container_width=True` (Streamlit >= 1.46).
Older installs (e.g. a system Python) either reject the keyword or expect an integer width (st.dataframe):
both raise TypeError, and the call is retried with the old argument (which re-raises if it was another error)."""


def stretch(fn, *args, **kwargs):
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)
