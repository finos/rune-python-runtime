# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

"""Metadata values assigned through models and COW proxies are converted."""

import json
from typing import Annotated, Optional

from pydantic import ConfigDict, Field

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.cow import rune_cow
from rune.runtime.func_proxy import rune_finalize_return
from rune.runtime.metadata import StrWithMeta
from rune.runtime.object_builder import ObjectBuilder


class Holder(BaseDataClass):
    """Generated-style model with metadata-annotated string fields."""

    model_config = ConfigDict(defer_build=True)
    code: Annotated[Optional[StrWithMeta], StrWithMeta.serializer(),
                    StrWithMeta.validator(('@scheme', ))] = Field(None)
    codes: Annotated[Optional[list[StrWithMeta | None]], StrWithMeta.serializer(),
                     StrWithMeta.validator(('@scheme', ))] = Field(None)


def _serialized(model: Holder) -> dict:
    return json.loads(model.rune_serialize())


def test_direct_assignment_converts_metadata_value() -> None:
    model = Holder()
    model.code = "X"

    assert isinstance(model.code, StrWithMeta)
    assert _serialized(model)["code"] == {"@data": "X"}


def test_cow_assignment_converts_metadata_value() -> None:
    model = rune_cow(Holder())
    model.code = "X"

    result = rune_finalize_return(model)

    assert isinstance(result.code, StrWithMeta)
    assert _serialized(result)["code"] == {"@data": "X"}


def test_cow_list_append_converts_metadata_value() -> None:
    model = rune_cow(Holder(codes=["Y"]))
    model.codes.append("X")

    result = rune_finalize_return(model)

    assert [type(item).__name__ for item in result.codes] == [
        "StrWithMeta",
        "StrWithMeta",
    ]
    assert _serialized(result)["codes"] == [
        {"@data": "Y"},
        {"@data": "X"},
    ]


def test_cow_list_assignment_converts_metadata_values() -> None:
    model = rune_cow(Holder())
    model.codes = ["X"]

    result = rune_finalize_return(model)

    assert [type(item).__name__ for item in result.codes] == ["StrWithMeta"]
    assert _serialized(result)["codes"] == [{"@data": "X"}]


def test_object_builder_assignment_still_converts_metadata_value() -> None:
    builder = ObjectBuilder(Holder)
    builder.code = "X"

    result = builder.to_model()

    assert isinstance(result.code, StrWithMeta)
    assert _serialized(result)["code"] == {"@data": "X"}
