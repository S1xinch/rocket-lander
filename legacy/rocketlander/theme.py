"""Every colour the app draws with, for the light theme (Paper Lab) and dark mode (Mission Control).

Drawing code reads colours from T (T.ink, T.panel, ...); use() swaps T's values in place,
so switching themes takes effect on the next frame.
"""
from types import SimpleNamespace


def _rgb(hex_):
    return tuple(int(hex_[i:i + 2], 16) for i in (1, 3, 5))


LIGHT = dict(
    screen="#F3F0E8", world="#F8F6F0", outside="#EDE9DF", grid="#E7E2D7",
    ink="#1C1B19", muted="#77736B", locked="#B9B2A4", panel="#FBFAF6", line="#DDD7CB", topbar="#FBFAF6",
    btn="#FBFAF6", btn_hover="#EFEBE2", btn_line="#D3CCBE", btn_on="#1C1B19", btn_on_text="#FBFAF6",
    accent="#E4572E", ok="#2F8F5B", fail="#D1432F", warn="#E9A400", banner="#FFF6DC",
    rocket="#F2B705", rocket_dark="#1C1B19", puff="#D2D7E1", stripe_a="#F2B705", stripe_b="#1C1B19",
    block_edge="#1C1B19", pad="#1C1B19", pad_shadow="#C9C2B4", pad_light="#F2B705", post="#B9B2A4",
    track="#ECE7DD", trail_ok="#9CC7AC", trail_bad="#D6D0C4", ray="#9DB8DA", wind="#9DB8DA",
    water="#9FC2E3", hull="#5E5B55", moon="#D3CEC4", moon_edge="#8C877E", crater="#B7B1A6",
    cp_todo="#2C6FB7", cp_done="#2F8F5B", card="#FFFFFF", pos="#E4572E", neg="#2C6FB7",
    bone="#1C1B19", ground="#E7E2D7", ghost="#CFC9BD", wing="#2C6FB7", sea="#D5E4F0", joint="#FFFFFF",
    stars=0,
)

DARK = dict(
    screen="#0B0E13", world="#0F131A", outside="#0B0E13", grid="#171C25",
    ink="#E7EAF0", muted="#8A93A2", locked="#4A5262", panel="#121720", line="#252C38", topbar="#0B0E13",
    btn="#161C26", btn_hover="#1F2633", btn_line="#2A3240", btn_on="#F2B33D", btn_on_text="#0B0E13",
    accent="#F2B33D", ok="#3ED598", fail="#FF5C4D", warn="#F2B33D", banner="#2A2416",
    rocket="#ECE8DD", rocket_dark="#1A1F28", puff="#9AA4B4", stripe_a="#2A313D", stripe_b="#1B2029",
    block_edge="#3A4352", pad="#2B3240", pad_shadow="#1A1F28", pad_light="#F2B33D", post="#2A3240",
    track="#1F2633", trail_ok="#2E6B52", trail_bad="#2C3340", ray="#2F4E7A", wind="#4C6D99",
    water="#1C3A5C", hull="#2B3240", moon="#3A414E", moon_edge="#5A6372", crater="#2F3540",
    cp_todo="#4C8DF6", cp_done="#3ED598", card="#0F131A", pos="#FF8F3D", neg="#4C8DF6",
    bone="#E7EAF0", ground="#1A1F28", ghost="#39414F", wing="#4C8DF6", sea="#16263A", joint="#0F131A",
    stars=260,
)

T = SimpleNamespace()


def use(dark):
    for k, v in (DARK if dark else LIGHT).items():
        setattr(T, k, _rgb(v) if isinstance(v, str) else v)
    T.dark = dark


use(False)
