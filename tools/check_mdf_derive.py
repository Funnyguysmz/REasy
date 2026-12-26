"""In-memory MDF2.32 derivation tests with synthetic donors and no game files."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.mdf.derive import MaterialDerivationError, derive_material
from file_handlers.mdf.mdf_file import MdfFile, MatData, MatHeader, ParamHeader, TexHeader


PATH = "test.mdf2.32"


def donor():
    file = MdfFile()
    file.file_version = 32
    for name in ("Wood", "Metal"):
        header = MatHeader(mat_name=name, mmtr_path="materials/test.mmtr", material_flags=7)
        material = MatData(header=header)
        material.textures = [TexHeader(tex_type="Base", tex_path="old/base.tex"),
                             TexHeader(tex_type="Normal", tex_path="old/normal.tex")]
        material.parameters = [ParamHeader(name="Tint", parameter=(.5, .25, .125, 1.)),
                               ParamHeader(name="Power", component_count=1, parameter=(1., 0., 0., 0.))]
        file.materials.append(material)
    return file


class DeriveTests(unittest.TestCase):
    def test_selection(self):
        raw = bytearray(donor().write())
        settings = dict(name="New", textures={"Base": "new/paint.tex"},
                        parameters={"Tint": (.25, .125, .5, 1), "Power": 2.25})
        changed = derive_material(raw, PATH, "Metal", **settings)
        self.assertEqual(raw, donor().write())
        self.assertEqual(changed, derive_material(raw, PATH, 1, **settings))
        self.assertEqual(changed, derive_material(changed, PATH, "New"))
        output = MdfFile()
        output.read(changed, PATH)
        material, = output.materials
        self.assertEqual(material.header.mat_name, "New")
        self.assertEqual(material.header.mmtr_path, "materials/test.mmtr")
        self.assertEqual(material.header.material_flags, 7)
        self.assertEqual([x.tex_path for x in material.textures], ["new/paint.tex", "old/normal.tex"])
        self.assertEqual(material.parameters[0].parameter, (.25, .125, .5, 1.))
        self.assertEqual(material.parameters[1].parameter, (2.25, 0., 0., 0.))

    def test_ambiguous(self):
        file = donor()
        file.materials[1].header.mat_name = "Wood"
        file.materials[0].textures.append(TexHeader(tex_type="Base", tex_path="other.tex"))
        file.materials[0].parameters.append(ParamHeader(name="Tint"))
        data = file.write()
        for selection, settings in [("Wood", {}), (0, dict(textures={"Base": "new.tex"})),
                                    (0, dict(parameters={"Tint": (1, 1, 1, 1)}))]:
            with self.subTest(selection=selection, settings=settings), self.assertRaises(MaterialDerivationError):
                derive_material(data, PATH, selection, **settings)

    def test_bad_values(self):
        data = donor().write()
        for key, value in (("Missing", 1), ("Tint", (1, 1, 1)), ("Power", [1, 1]), ("Power", "1"),
                           ("Power", False), ("Power", float("nan")), ("Power", float("inf")), ("Power", 1.e50)):
            with self.subTest(key=key, value=value), self.assertRaises(MaterialDerivationError):
                derive_material(data, PATH, 0, parameters={key: value})
        for path in ("image.tex.42", "image.png", "../image.tex", "/image.tex", "a\0.tex", "X" + ":/file.tex"):
            with self.subTest(path=path), self.assertRaises(MaterialDerivationError):
                derive_material(data, PATH, 1, textures={"Base": path})
        for name in ("", "broken\0name", " "):
            with self.subTest(name=name), self.assertRaises(MaterialDerivationError):
                derive_material(data, PATH, 0, name=name)

    def test_bad_selection(self):
        data = donor().write()
        for key in (-1, 2, True, "wood", "missing"):
            with self.subTest(key=key), self.assertRaises(MaterialDerivationError):
                derive_material(data, PATH, key)
        with self.assertRaises(MaterialDerivationError):
            derive_material(data, PATH, 1, textures={"Missing": "new.tex"})

    def test_unsupported_source(self):
        data = donor().write()
        with self.assertRaises(MaterialDerivationError):
            derive_material(data, "test.mdf2.51", 0)
        with self.assertRaises(MaterialDerivationError):
            derive_material(data + b"unexpected", PATH, 0)
        file = donor()
        file.header.meshlet_material = True
        with self.assertRaises(MaterialDerivationError):
            derive_material(file.write(), PATH, 0)


if __name__ == "__main__":
    unittest.main()
