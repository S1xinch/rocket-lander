from rocketlander import theme


def test_both_themes_set_every_colour_and_switch():
    assert theme.LIGHT.keys() == theme.DARK.keys()
    theme.use(True)
    assert theme.T.dark and theme.T.panel == (0x12, 0x17, 0x20)
    theme.use(False)
    assert not theme.T.dark and theme.T.panel == (0xFB, 0xFA, 0xF6)
