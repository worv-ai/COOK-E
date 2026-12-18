"""Geometry queries shared by the inherited, task-owned Human skill phases."""

PREFIX = "prop_"


def assembly_stations(config):
    return config.get("assembly_stations") or [dict(
        id="01", board="assembly_board", site="assembly_slot_01",
        top_staging_site="assembly_slot_01_top_cookie_staging")]


def skewer_staging_entry(config, skewer):
    name = skewer.removeprefix(PREFIX)
    return next((row for row in config.get("skewers", ()) if row["name"].removeprefix(PREFIX) == name), {})


def staging_support_names(config, skewer):
    names = skewer_staging_entry(config, skewer).get("staging_support_geoms")
    return None if names is None else tuple(name.removeprefix(PREFIX) for name in names)
