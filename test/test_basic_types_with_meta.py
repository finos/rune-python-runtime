# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

'''test module for the annotated base rune types'''
import json
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from typing import Annotated, Optional

import pytest
from pydantic import ConfigDict, Field, ValidationError

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.cow import _rune_cow
from rune.runtime.func_proxy import _rune_finalize_return
from rune.runtime.metadata import (
    DateTimeWithMeta,
    DateWithMeta,
    IntWithMeta,
    NumberWithMeta,
    StrWithMeta,
    TimeWithMeta,
    _EnumWithMetaMixin,
    _EnumWrapper,
)
from rune.runtime.object_builder import ObjectBuilder


class Holder(BaseDataClass):
    '''Generated scheme fields from #99.'''
    model_config = ConfigDict(defer_build=True)
    code: Annotated[Optional[StrWithMeta], StrWithMeta._serializer(),
                    StrWithMeta._validator(('@scheme',))] = Field(None)
    codes: Annotated[Optional[list[StrWithMeta | None]], StrWithMeta._serializer(),
                     StrWithMeta._validator(('@scheme',))] = Field(None)


def test_object_builder_assignment_still_converts_metadata_value():
    builder = ObjectBuilder(Holder)
    builder.code = 'X'
    result = builder.to_model()
    assert isinstance(result.code, StrWithMeta)
    assert json.loads(result.rune_serialize())['code'] == {'@data': 'X'}


@pytest.mark.parametrize('cow', [False, True])
def test_assignment_converts_metadata_value(cow):
    source = Holder()
    model = _rune_cow(source) if cow else source
    model.code = 'X'
    assert isinstance(model.code, StrWithMeta)
    result = _rune_finalize_return(model)
    assert isinstance(result.code, StrWithMeta)
    assert json.loads(result.rune_serialize())['code'] == {'@data': 'X'}
    if cow:
        assert source.code is None


@pytest.mark.parametrize('cow', [False, True])
@pytest.mark.parametrize('append', [False, True])
def test_list_writes_convert_metadata_values(cow, append):
    source = Holder(codes=['Y'])
    model = _rune_cow(source) if cow else source
    if append:
        model.codes.append('X')
    else:
        model.codes = ['X']
    assert all(isinstance(item, StrWithMeta) for item in model.codes)
    result = _rune_finalize_return(model)
    assert all(isinstance(item, StrWithMeta) for item in result.codes)
    expected = ['Y', 'X'] if append else ['X']
    assert json.loads(result.rune_serialize())['codes'] == [{'@data': s} for s in expected]
    if cow:
        assert source.codes == ['Y']


class AnnotatedStringModel(BaseDataClass):
    '''string test class'''
    currency: Annotated[StrWithMeta,
                        StrWithMeta._serializer(),
                        StrWithMeta._validator(('@scheme',))
    ] = Field(..., description="Test currency")


class AnnotatedNumberModel(BaseDataClass):
    '''number test class'''
    amount: Annotated[NumberWithMeta,
                      NumberWithMeta._serializer(),
                      NumberWithMeta._validator(('@scheme',))
    ] = Field(..., description="Test amount", decimal_places=3)


class AnnotatedDateModel(BaseDataClass):
    '''date test class'''
    date: Annotated[DateWithMeta,
                    DateWithMeta._serializer(),
                    DateWithMeta._validator(('@scheme',))
    ] = Field(..., description="Test date")


class OptionalAnnotatedDateModel(BaseDataClass):
    '''Optional date with the validator wrapping the nullable type.'''
    date: Annotated[DateWithMeta | None,
                    DateWithMeta._serializer(),
                    DateWithMeta._validator(('@scheme',))
    ] = Field(None, description="Optional test date", validate_default=True)


class AnnotatedDateTimeModel(BaseDataClass):
    '''datetime test class'''
    datetime: Annotated[DateTimeWithMeta,
                        DateTimeWithMeta._serializer(),
                        DateTimeWithMeta._validator(('@scheme',))
    ] = Field(..., description="Test datetime")


class AnnotatedTimeModel(BaseDataClass):
    '''datetime test class'''
    time: Annotated[TimeWithMeta,
                    TimeWithMeta._serializer(),
                    TimeWithMeta._validator(('@scheme',))
    ] = Field(..., description="Test time")


class StrWithMetaModel(BaseDataClass):
    '''generic meta support test case'''
    currency: Annotated[StrWithMeta,
                        StrWithMeta._serializer(),
                        StrWithMeta._validator(('@scheme', '@key'))
    ] = Field(..., description="Test currency")


class StrWithMetaAndConstraintsModel(BaseDataClass):
    '''meta and string constraints test case'''
    currency: Annotated[StrWithMeta,
                        StrWithMeta._serializer(),
                        StrWithMeta._validator(('@scheme', '@key'))
    ] = Field(..., description="Test currency",
              min_length=3, max_length=5, pattern=r'^[A-Z]*$')


class ConstrainedNumberModel(BaseDataClass):
    '''number test class'''
    amount: Annotated[NumberWithMeta,
                      NumberWithMeta._serializer(),
                      NumberWithMeta._validator(('@scheme',))
    ] = Field(..., description="Test amount", decimal_places=3, ge=0)


class EnumType(_EnumWithMetaMixin, Enum):
    '''test rune enum'''
    A = "A"
    B = "B"
    C = "C"


class AnnotatedEnumModel(BaseDataClass):
    '''string test class'''
    enum_t: Annotated[EnumType,
                      EnumType._serializer(),
                      EnumType._validator(
                          ('@scheme', ))] = Field(..., description='')


class OptionalAnnotatedEnumModel(BaseDataClass):
    '''Optional enum with metadata around the entire nullable type.'''
    enum_t: Annotated[EnumType | None,
                      EnumType._serializer(),
                      EnumType._validator(('@scheme',))] = Field(
                          None, validate_default=True)


class OptionalInteger(BaseDataClass):
    count: Annotated[IntWithMeta | None, IntWithMeta._serializer(),
                     IntWithMeta._validator(('@scheme',))] = None


@pytest.mark.parametrize('cls, field, value, wrapper, expected', [
    (AnnotatedNumberModel, 'amount', IntWithMeta(2), NumberWithMeta, Decimal(2)),
    (AnnotatedNumberModel, 'amount', StrWithMeta('2.30'), NumberWithMeta, Decimal('2.30')),
    (AnnotatedDateModel, 'date', StrWithMeta('2024-01-01'), DateWithMeta, date(2024, 1, 1)),
    (AnnotatedEnumModel, 'enum_t', StrWithMeta('B'), _EnumWrapper, EnumType.B),
])
def test_compatible_wrapped_inputs_use_destination_type(cls, field, value, wrapper, expected):
    data = {field: value}
    constructed = cls(**data)
    built = ObjectBuilder(cls, **data).to_model()
    assigned = cls(**{field: {'@data': expected, '@scheme': 'existing'}})
    setattr(assigned, field, value)
    for model in (constructed, built, assigned):
        stored = getattr(model, field)
        assert isinstance(stored, wrapper) and stored == expected
        assert model.validate_model() == []
    assert constructed.rune_serialize() == built.rune_serialize()
    assert getattr(assigned, field).get_meta('scheme') == 'existing'
    assert value._get_rune_parent() is None


def test_enum_factory_accepts_wrapped_string_and_preserves_enum_wrapper():
    wrapped = EnumType._deserialize(StrWithMeta('B'), allowed_meta={'@scheme'})
    assert wrapped.enum_instance is EnumType.B
    wrapped.set_meta(scheme='supplied')
    assert EnumType._deserialize(wrapped, allowed_meta={'@scheme'}) is wrapped
    model = AnnotatedEnumModel(enum_t='A')
    model.enum_t = wrapped
    assert model.enum_t is wrapped
    assert model.enum_t.get_meta('scheme') == 'supplied'


def test_validate_attribs_catches_forbidden_metadata():
    class KeyedCodes(BaseDataClass):
        codes: Annotated[list[StrWithMeta], StrWithMeta._serializer(),
                         StrWithMeta._validator(('@key:external', '@scheme'))]

    shared = StrWithMeta('A', scheme='allowed')
    scheme_only = Holder(code=shared)
    keyed = KeyedCodes(codes=[shared])
    # Reuse adds permission slots. An empty slot is still unset metadata.
    assert keyed.codes[0] is scheme_only.code is shared
    assert scheme_only.validate_attribs() == scheme_only.validate_model() == []
    shared.set_meta(key_external='unexpected')
    assert keyed.validate_model() == []
    for validate in (scheme_only.validate_attribs, scheme_only.validate_model):
        with pytest.raises(ValidationError, match='populated metadata') as failure:
            validate()
        assert [e['loc'] for e in failure.value.errors()] == [('code',)]
    assert shared._serialise_meta() == {'@scheme': 'allowed', '@key:external': 'unexpected'}
    shared.set_meta(key_external=None)
    assert scheme_only.validate_model() == []


def test_stored_metadata_validation_does_not_add_permissions():
    model = Holder()
    shared = StrWithMeta('A')
    model.__dict__['code'] = shared
    assert model.validate_attribs() == model.validate_model() == []
    with pytest.raises(ValueError, match='Not allowed metadata'):
        shared.set_meta(scheme='uninitialized')


@pytest.mark.parametrize('cls, field, initial, replacement, wrapper', [
    (Holder, 'code', 'X', '', StrWithMeta),
    (OptionalInteger, 'count', 1, 0, IntWithMeta),
    (AnnotatedNumberModel, 'amount', 12, Decimal('0.05'), NumberWithMeta),
    (AnnotatedDateModel, 'date', '2025-02-10', date(2026, 2, 10), DateWithMeta),
    (AnnotatedTimeModel, 'time', '12:30', time(11, 30), TimeWithMeta),
    (AnnotatedDateTimeModel, 'datetime', '2025-02-10T12:30', datetime(2026, 2, 10), DateTimeWithMeta),
    (AnnotatedEnumModel, 'enum_t', 'A', EnumType.B, _EnumWrapper),
])
@pytest.mark.parametrize('cow', [False, True])
def test_native_assignment_preserves_scheme(cls, field, initial, replacement, wrapper, cow):
    source = cls(**{field: {'@data': initial, '@scheme': 'old'}})
    model = _rune_cow(source) if cow else source
    original = getattr(model, field)
    setattr(model, field, replacement)
    value = getattr(model, field)
    assert isinstance(value, wrapper)
    assert value == replacement and value is not original
    assert value._serialise_meta() == {'@scheme': 'old'}
    result = _rune_finalize_return(model)
    assert value._get_rune_parent() is result
    assert result.validate_model() == []
    if cow:
        assert getattr(source, field) is original
        assert original._get_rune_parent() is source


def test_scalar_replacement_copies_only_scheme_and_respects_explicit_wrappers():
    model = StrWithMetaModel(currency={'@data': 'EUR', '@key': 'k', '@scheme': 'old'})
    model.currency = 'USD'
    assert model.currency._serialise_meta() == {'@scheme': 'old'}
    for explicit in (StrWithMeta('GBP', scheme='new'), StrWithMeta('JPY')):
        model.currency = explicit
        assert model.currency is explicit
    assert model.currency._serialise_meta() == {}
    with pytest.raises(ValueError, match='populated metadata'):
        model.currency = StrWithMeta('X', key_external='forbidden')
    assert model.currency is explicit


def test_cow_preserves_explicit_wrapper_and_source_parent():
    source = Holder(code={'@data': 'X', '@scheme': 'old'})
    draft = _rune_cow(source)
    draft.code = source.code
    assert draft.code is source.code
    assert source.code._get_rune_parent() is source
    draft.code = 'Y'
    assert draft.code._serialise_meta() == {'@scheme': 'old'}
    assert source.code == 'X'


def test_assignment_defers_field_constraints():
    model = StrWithMetaAndConstraintsModel(currency='EUR')
    model.currency = 'x'
    assert isinstance(model.currency, StrWithMeta)
    with pytest.raises(ValidationError):
        model.validate_model()
    number = ConstrainedNumberModel(amount=1)
    number.amount = -1
    assert isinstance(number.amount, NumberWithMeta)
    with pytest.raises(ValidationError):
        number.validate_model()


@pytest.mark.parametrize('strict', [True, False])
@pytest.mark.parametrize('cls, field, initial, invalid', [
    (Holder, 'code', 'X', 42),
    (Holder, 'code', 'X', {'@data': 'wire only'}),
    (OptionalInteger, 'count', 1, '1'),
    (AnnotatedNumberModel, 'amount', 12, 'invalid'),
    (AnnotatedDateModel, 'date', '2025-02-10', '2025-02-29'),
    (AnnotatedTimeModel, 'time', '12:30', '25:00'),
    (AnnotatedDateTimeModel, 'datetime', '2025-02-10T12:30', 'bad'),
    (AnnotatedEnumModel, 'enum_t', 'A', 'unknown'),
])
def test_invalid_assignments_wait_for_explicit_validation(cls, field, initial, invalid, strict):
    model = cls(**{field: initial})
    setattr(model, field, invalid)
    assert getattr(model, field) is invalid
    error, = model.validate_model(strict=strict, raise_exc=False)
    assert [e['loc'] for e in error.errors()] == [(field,)]
    assert getattr(model, field) is invalid


@pytest.mark.parametrize('strict', [True, False])
def test_validation_and_serialization_reject_unconverted_storage(strict):
    model = Holder(code='old', codes=['A', 'B'])
    model.__dict__['code'] = 'raw'
    list.__setitem__(model.codes, 1, 'raw')
    for validate in (model.validate_attribs, model.validate_model, model.rune_serialize):
        with pytest.raises(ValidationError) as failure:
            validate(strict=strict)
        assert [e['loc'] for e in failure.value.errors()] == [('code',), ('codes', 1)]
    assert type(model.code) is type(model.codes[1]) is str
    assert model.codes[0]._get_rune_parent() is model


def test_raw_enum_is_invalid_even_when_member_is_valid():
    model = SchemedEnumList(values=['A'])
    list.__setitem__(model.values, 0, EnumType.A)
    with pytest.raises(ValidationError) as failure:
        model.validate_attribs()
    assert failure.value.errors()[0]['loc'] == ('values', 0)


@pytest.mark.parametrize('invalid', [None, 'bad-number', object()])
def test_invalid_number_list_item_waits_for_validation(invalid):
    class Amounts(BaseDataClass):
        amounts: Annotated[list[NumberWithMeta], NumberWithMeta._serializer(),
                           NumberWithMeta._validator(('@scheme',))]

    model = Amounts(amounts=[1])
    model.amounts.append(invalid)
    assert model.amounts[1] is invalid
    with pytest.raises(ValidationError) as failure:
        model.validate_model()
    assert [e['loc'] for e in failure.value.errors()] == [('amounts', 1)]


@pytest.mark.parametrize('cow', [False, True])
def test_optional_enum_assignment_and_clear(cow):
    source = OptionalAnnotatedEnumModel()
    model = _rune_cow(source) if cow else source
    model.enum_t = EnumType.A
    assert isinstance(model.enum_t, _EnumWrapper)
    model.enum_t = 'B'
    assert model.enum_t.enum_instance is EnumType.B
    model.enum_t = None
    assert model.enum_t is None
    assert _rune_finalize_return(model).validate_model() == []


def test_metadata_rules_follow_generator_rebuild():
    class Deferred(BaseDataClass):
        code: None = None
        codes: None = None

    Deferred().code = None
    for name, field in Holder.model_fields.items():
        Deferred.model_fields[name].annotation = field.annotation
        Deferred.model_fields[name].metadata = field.metadata.copy()
        Deferred.__annotations__[name] = Holder.__annotations__[name]
    Deferred.model_rebuild(force=True)
    model = Deferred()
    model.code = 'X'
    assert isinstance(model.code, StrWithMeta)
    model.codes = ['Y']
    assert isinstance(model.codes[0], StrWithMeta)


class SchemedEnumList(BaseDataClass):
    '''A generated (1..2) enum field with scheme metadata (#83).'''
    values: Annotated[list[EnumType | None], EnumType._serializer(),
                      EnumType._validator(('@scheme',))] = Field(..., min_length=1, max_length=2)


@pytest.fixture(params=[
    pytest.param(lambda cls, data: cls(**data), id='constructor'),
    pytest.param(lambda cls, data: cls.model_validate(data), id='model_validate'),
    pytest.param(lambda cls, data: cls.model_validate_json(json.dumps(data)),
                 id='model_validate_json'),
    pytest.param(lambda cls, data: cls.rune_deserialize(data),
                 id='rune_deserialize'),
])
def load_enum_model(request):
    '''Exercise the public construction and deserialization entry points.'''
    return request.param


def test_dump_annotated_string_simple():
    '''test the annotated string'''
    model = AnnotatedStringModel(currency='EUR')
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"currency":{"@data":"EUR"}}', 'explicit string failed'

    model = AnnotatedStringModel(currency=StrWithMeta('EUR'))
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"currency":{"@data":"EUR"}}', 'annotated string failed'


def test_annotated_string_with_forbidden_meta():
    '''test exception when extra meta is passed'''
    with pytest.raises(ValidationError):
        AnnotatedStringModel(currency=StrWithMeta(
            'EUR', scheme='http://fpml.org', key='currency-1'))


def test_dump_annotated_string_scheme():
    '''test the scheme treatment'''
    model = AnnotatedStringModel(
        currency=StrWithMeta('EUR', scheme='http://fpml.org'))
    json_str = model.model_dump_json(exclude_unset=True)
    assert (
        json_str == '{"currency":{"@scheme":"http://fpml.org","@data":"EUR"}}')


def test_load_annotated_string_simple():
    '''test the loading of annotated strings'''
    simple_json = '{"currency":{"@data":"EUR"}}'
    model = AnnotatedStringModel.model_validate_json(simple_json)
    assert model.currency == 'EUR', 'currency differs'
    assert model.currency.get_meta('@scheme') is None, 'scheme is not None'


def test_load_annotated_string_scheme():
    '''test the loading of annotated with a scheme strings'''
    scheme_json = '{"currency":{"@data":"EUR","@scheme":"http://fpml.org"}}'
    model = AnnotatedStringModel.model_validate_json(scheme_json)
    assert model.currency == 'EUR', 'currency differs'
    assert model.currency.get_meta('@scheme') == 'http://fpml.org'


def test_dump_annotated_number_simple():
    '''test the annotated string'''
    model = AnnotatedNumberModel(amount=10)
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"amount":{"@data":"10"}}', 'explicit int failed'

    model = AnnotatedNumberModel(amount="10.344")
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"amount":{"@data":"10.344"}}', 'explicit string failed'

    model = AnnotatedNumberModel(amount=NumberWithMeta(10))
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"amount":{"@data":"10"}}', 'annotated number failed'


def test_dump_annotated_number_scheme():
    '''test the annotated string'''
    model = AnnotatedNumberModel(
        amount=NumberWithMeta(10, scheme='http://fpml.org'))
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"amount":{"@scheme":"http://fpml.org","@data":"10"}}'


def test_load_annotated_number():
    '''test the loading of annotated with a scheme strings'''
    scheme_json = '{"amount":{"@data":"10"}}'
    model = AnnotatedNumberModel.model_validate_json(scheme_json)
    assert model.amount == 10, 'string amount differs'

    scheme_json = '{"amount":{"@data":10}}'
    model = AnnotatedNumberModel.model_validate_json(scheme_json)
    assert model.amount == 10, 'int amount differs'

    scheme_json = '{"amount":{"@data":"10.3"}}'
    model = AnnotatedNumberModel.model_validate_json(scheme_json)
    assert model.amount == Decimal("10.3"), 'float amount differs'


def test_load_annotated_number_scheme():
    '''test the loading of annotated with a scheme strings'''
    scheme_json = '{"amount":{"@data":"10","@scheme":"http://fpml.org"}}'
    model = AnnotatedNumberModel.model_validate_json(scheme_json)
    assert model.amount == 10, 'amount differs'
    assert model.amount.get_meta('@scheme') == 'http://fpml.org'


def test_fail_load_annotated_number():
    '''test the loading of annotated with a scheme strings'''
    scheme_json = '{"amount":{"@data":"10.1234","@scheme":"http://fpml.org"}}'
    with pytest.raises(ValidationError):
        AnnotatedNumberModel.model_validate_json(scheme_json)


def test_fail_create_annotated_number():
    '''test the loading of annotated with a scheme strings'''
    with pytest.raises(ValidationError):
        AnnotatedNumberModel(amount=NumberWithMeta("1.1234"))


def test_fail_create_annotated_number_():
    '''test the loading of annotated with a scheme strings'''
    with pytest.raises(ValidationError):
        AnnotatedNumberModel(amount="10.1234")


def test_dump_annotated_date_simple():
    '''test the annotated string'''
    model = AnnotatedDateModel(date="2024-10-10")
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"date":{"@data":"2024-10-10"}}'

    model = AnnotatedDateModel(date=DateWithMeta("2024-10-10"))
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"date":{"@data":"2024-10-10"}}'


def test_dump_annotated_date_date():
    '''test the annotated string'''
    model = AnnotatedDateModel(date=date(2024, 10, 10))
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"date":{"@data":"2024-10-10"}}'

    model = AnnotatedDateModel(date=DateWithMeta(date(2024, 10, 10)))
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"date":{"@data":"2024-10-10"}}'


@pytest.mark.parametrize('data', [{}, {'date': None}])
def test_create_optional_annotated_date_with_none(data):
    '''Accept omitted and explicit None values during construction.'''
    model = OptionalAnnotatedDateModel(**data)
    assert model.date is None


@pytest.mark.parametrize('data', [{}, {'date': None}])
@pytest.mark.parametrize('method', ['model_validate', 'rune_deserialize'])
def test_deserialize_optional_annotated_date_with_none(data, method):
    '''Accept absent optional dates through the public dictionary APIs.'''
    model = getattr(OptionalAnnotatedDateModel, method)(data)
    assert model.date is None


@pytest.mark.parametrize('json_str', ['{}', '{"date":null}'])
def test_load_optional_annotated_date_with_none(json_str):
    '''Accept omitted dates and JSON null with default validation enabled.'''
    model = OptionalAnnotatedDateModel.model_validate_json(json_str)
    assert model.date is None


@pytest.mark.parametrize('options, expected', [
    ({}, {'date': None}),
    ({'exclude_none': True}, {}),
    ({'exclude_defaults': True}, {}),
])
def test_optional_annotated_date_serializes_none(options, expected):
    '''Null basic values honor the public dump options.'''
    model = OptionalAnnotatedDateModel(date=None)

    assert model.model_dump(**options) == expected
    assert json.loads(model.model_dump_json(**options)) == expected
    written = json.loads(model.rune_serialize(**({'exclude_defaults': False} | options)))
    assert ('date' in written) == ('date' in expected)


@pytest.mark.parametrize('value', [
    '2024-10-10',
    {'@data': '2024-10-10', '@scheme': 'http://fpml.org'},
])
def test_create_optional_annotated_date_with_value(value):
    '''Continue to convert date values and retain their metadata.'''
    model = OptionalAnnotatedDateModel(date=value)
    assert isinstance(model.date, DateWithMeta)
    assert model.date == date(2024, 10, 10)
    expected_scheme = 'http://fpml.org' if isinstance(value, dict) else None
    assert model.date.get_meta('scheme') == expected_scheme


def test_create_required_annotated_date_with_none():
    '''Reject None for a required date with a Pydantic validation error.'''
    with pytest.raises(ValidationError):
        AnnotatedDateModel(date=None)


@pytest.mark.parametrize('method', ['model_validate', 'rune_deserialize'])
def test_deserialize_required_annotated_date_with_none(method):
    '''Dictionary APIs must still reject None for a required date.'''
    with pytest.raises(ValidationError):
        getattr(AnnotatedDateModel, method)({'date': None})


def test_load_required_annotated_date_with_none():
    '''JSON null must still be invalid for a required date.'''
    with pytest.raises(ValidationError):
        AnnotatedDateModel.model_validate_json('{"date":null}')


def test_annotated_date_fail():
    '''test instantiation failure with an incorrect type'''
    with pytest.raises(AttributeError):
        AnnotatedDateModel(date=10)


def test_date_with_meta_fail():
    '''test instantiation failure with an incorrect type'''
    with pytest.raises(TypeError):
        DateWithMeta(10)


def test_load_annotated_date_scheme():
    '''test the loading of annotated with a scheme strings'''
    scheme_json = '{"date":{"@data":"2024-10-10","@scheme":"http://fpml.org"}}'
    model = AnnotatedDateModel.model_validate_json(scheme_json)
    assert model.date == date(2024, 10, 10), 'date differs'
    assert model.date.get_meta('scheme') == 'http://fpml.org', 'scheme differs'


def test_dump_annotated_datetime_simple():
    '''test the annotated string'''
    model = AnnotatedDateTimeModel(datetime="2024-10-10T01:01:01")
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"datetime":{"@data":"2024-10-10T01:01:01"}}'

    model = AnnotatedDateTimeModel(
        datetime=DateTimeWithMeta("2024-10-10T01:01:01"))
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"datetime":{"@data":"2024-10-10T01:01:01"}}'


def test_load_annotated_datetime_scheme():
    '''test the loading of annotated with a scheme strings'''
    scheme_json = ('{"datetime":{"@data":"2024-10-10T01:01:01",'
                   '"@scheme":"http://fpml.org"}}')
    model = AnnotatedDateTimeModel.model_validate_json(scheme_json)
    assert model.datetime == datetime(2024, 10, 10, 1, 1, 1), 'datetime differs'
    assert model.datetime.get_meta('scheme') == 'http://fpml.org'


def test_dump_annotated_time_simple():
    '''test the annotated string'''
    model = AnnotatedTimeModel(time="01:01:01.000087")
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"time":{"@data":"01:01:01.000087"}}'

    model = AnnotatedTimeModel(time=TimeWithMeta("01:01:01"))
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str == '{"time":{"@data":"01:01:01"}}'


def test_load_annotated_time_scheme():
    '''test the loading of annotated with a scheme strings'''
    scheme_json = (
        '{"time":{"@data":"01:01:01.000087","@scheme":"http://fpml.org"}}')
    model = AnnotatedTimeModel.model_validate_json(scheme_json)
    assert model.time == time(1, 1, 1, 87), 'time differs'
    assert model.time.get_meta('scheme') == 'http://fpml.org', 'scheme differs'


def test_generic_string_with_meta():
    '''generic meta support'''
    model = StrWithMetaModel(currency='EUR')
    assert model.currency == 'EUR'

    model = StrWithMetaModel(currency=StrWithMeta(
        'EUR', scheme='http://fpml.org', key='currency-1'))
    assert model.currency == 'EUR'
    # pylint: disable=no-member
    assert model.currency.get_meta('@scheme') == 'http://fpml.org'
    assert model.currency.get_meta('@key') == 'currency-1'

    json_str = model.model_dump_json(exclude_unset=True)
    j_dict = json.loads(json_str)
    assert j_dict['currency']['@data'] == 'EUR'
    assert j_dict['currency']['@scheme'] == 'http://fpml.org'
    assert j_dict['currency']['@key'] == 'currency-1'


def test_load_generic_string_with_meta():
    '''load json with generic meta support'''
    simple_json = (
        '{"currency":{"@data":"EUR","@scheme":"http://fpml.org",'
        '"@key":"currency-1"}}'
    )
    model = StrWithMetaModel.model_validate_json(simple_json)
    assert model.currency == 'EUR'
    assert model.currency.get_meta('@scheme') == 'http://fpml.org'
    assert model.currency.get_meta('@key') == 'currency-1'


def test_generic_string_with_forbidden_meta():
    '''test exception when extra meta is passed'''
    with pytest.raises(ValidationError):
        StrWithMetaModel(currency=StrWithMeta(
            'EUR', scheme='http://fpml.org', key='currency-1', ref='blah'))


def test_create_constrained_str_model():
    '''test the creation of the constrained str model'''
    model = StrWithMetaAndConstraintsModel(currency='EUR')
    assert model.currency == 'EUR'


def test_fail_min_create_constrained_str_model():
    '''test the creation of the constrained str model'''
    with pytest.raises(ValidationError):
        StrWithMetaAndConstraintsModel(currency='EU')


def test_fail_max_create_constrained_str_model():
    '''test the creation of the constrained str model'''
    with pytest.raises(ValidationError):
        StrWithMetaAndConstraintsModel(currency='EUROOO')


def test_fail_pattern_create_constrained_str_model():
    '''test the creation of the constrained str model'''
    with pytest.raises(ValidationError):
        StrWithMetaAndConstraintsModel(currency='EUR1')


def test_fail_create_constrained_num_model():
    '''test the creation of the constrained str model'''
    with pytest.raises(ValidationError):
        ConstrainedNumberModel(amount=NumberWithMeta(-1))


def test_annotated_enum_assignment():
    '''test assignment'''
    model = AnnotatedEnumModel(enum_t=EnumType.B)
    assert model.enum_t == EnumType.B
    assert isinstance(model.enum_t, _EnumWrapper)

    model.enum_t = EnumType.C
    assert model.enum_t != EnumType.B
    assert isinstance(model.enum_t, _EnumWrapper)


@pytest.mark.parametrize('data', [{}, {'enum_t': None}])
def test_optional_annotated_enum_accepts_none(load_enum_model, data):
    '''Accept omitted values and explicit None, including validated defaults.'''
    model = load_enum_model(OptionalAnnotatedEnumModel, data)
    assert model.enum_t is None


@pytest.mark.parametrize('data', [{}, {'enum_t': None}])
def test_required_annotated_enum_rejects_none(load_enum_model, data):
    '''Missing and null non-nullable enums must raise ValidationError.'''
    with pytest.raises(ValidationError) as error:
        load_enum_model(AnnotatedEnumModel, data)
    assert error.value.errors()[0]['loc'] == ('enum_t',)


@pytest.mark.parametrize('value', [
    'A',
    {'@data': 'A', '@scheme': 'http://fpml.org'},
])
def test_optional_annotated_enum_retains_value_and_metadata(load_enum_model, value):
    '''Continue to wrap enum values and round-trip their metadata.'''
    model = load_enum_model(OptionalAnnotatedEnumModel, {'enum_t': value})
    assert isinstance(model.enum_t, _EnumWrapper)
    assert model.enum_t.enum_instance is EnumType.A
    expected_scheme = value.get('@scheme') if isinstance(value, dict) else None
    assert model.enum_t.get_meta('scheme') == expected_scheme

    expected = value if isinstance(value, dict) else {'@data': value}
    assert model.model_dump(warnings='error')['enum_t']['@data'] is EnumType.A
    serialized = model.model_dump_json(warnings='error')
    assert json.loads(serialized) == {'enum_t': expected}
    restored = OptionalAnnotatedEnumModel.model_validate_json(serialized)
    assert restored.enum_t.enum_instance is EnumType.A
    assert restored.enum_t.get_meta('scheme') == expected_scheme


@pytest.mark.parametrize('values', [[], ['A', 'B', 'C'], None, 'A', {'@data': 'B'}])
def test_enum_list_enforces_cardinality_and_shape(load_enum_model, values):
    '''Reject invalid list lengths and scalar values before decoding a list as one enum.'''
    with pytest.raises(ValidationError) as error:
        load_enum_model(SchemedEnumList, {'values': values})
    assert [e['loc'] for e in error.value.errors()] == [('values',)]


def test_scalar_enum_rejects_list(load_enum_model):
    with pytest.raises(ValidationError) as error:
        load_enum_model(AnnotatedEnumModel, {'enum_t': ['A']})
    assert [e['loc'] for e in error.value.errors()] == [('enum_t',)]


@pytest.mark.parametrize('size', [0, 3])
def test_enum_list_rechecks_cardinality_after_mutation(size):
    model = SchemedEnumList(values=[EnumType.A])
    model.values *= size

    with pytest.raises(ValidationError):
        model.validate_model()
    with pytest.raises(ValidationError):
        model.rune_serialize()


@pytest.mark.parametrize('values', [
    [None],
    [{'@data': 'A', '@scheme': 'first'}, None],
    [{'@data': 'A', '@scheme': 'first'}, {'@data': 'B', '@scheme': 'second'}],
])
def test_enum_list_round_trips_metadata_and_declared_nulls(load_enum_model, values):
    model = load_enum_model(SchemedEnumList, {'values': values})
    assert model.validate_model() == []
    assert json.loads(model.rune_serialize(warnings='error'))['values'] == values


@pytest.mark.parametrize('values', [
    ['invalid', {'@data': 'also invalid'}],
    [{'@data': None}, ['A']],
    [123, {'@data': 'B', '@key': 'not allowed'}],
])
def test_enum_list_reports_each_invalid_item(load_enum_model, values):
    with pytest.raises(ValidationError) as error:
        load_enum_model(SchemedEnumList, {'values': values})
    assert [e['loc'] for e in error.value.errors()] == [('values', 0), ('values', 1)]


def test_enum_list_rejects_members_and_wrappers_from_another_enum():
    class OtherEnum(_EnumWithMetaMixin, Enum):
        A = 'A'

    wrapped = OtherEnum._deserialize('A', allowed_meta=set())
    values = [OtherEnum.A, wrapped]
    with pytest.raises(ValidationError) as error:
        SchemedEnumList.model_validate({'values': values})

    model = SchemedEnumList(values=[EnumType.A])
    model.values = values
    (revalidation_error,) = model.validate_model(raise_exc=False)
    for failure in (error.value, revalidation_error):
        assert [(e['loc'], e['type']) for e in failure.errors()] == [
            (('values', 0), 'rune_enum_type'),
            (('values', 1), 'rune_enum_type'),
        ]


def test_enum_list_rejects_undeclared_null_item(load_enum_model):
    class RequiredItems(BaseDataClass):
        values: Annotated[list[EnumType], EnumType._serializer(), EnumType._validator()]

    with pytest.raises(ValidationError) as error:
        load_enum_model(RequiredItems, {'values': ['A', None]})
    assert [e['loc'] for e in error.value.errors()] == [('values', 1)]


def test_enum_list_retains_values_from_generated_with_meta_factory():
    wrapped = EnumType._deserialize({'@data': EnumType.A, '@scheme': 'first'}, allowed_meta={'@scheme'})
    model = SchemedEnumList(values=[wrapped, EnumType.B])

    assert model.values[0] is wrapped
    assert json.loads(model.rune_serialize())['values'] == [
        {'@data': 'A', '@scheme': 'first'}, {'@data': 'B'},
    ]


def test_optional_annotated_enum_accepts_enum_instance():
    '''Keep accepting enum instances as well as strings and metadata objects.'''
    model = OptionalAnnotatedEnumModel(enum_t=EnumType.A)
    assert isinstance(model.enum_t, _EnumWrapper)
    assert model.enum_t.enum_instance is EnumType.A


@pytest.mark.parametrize('options, expected', [
    ({}, {'enum_t': None}),
    ({'exclude_none': True}, {}),
    ({'exclude_defaults': True}, {}),
])
def test_optional_annotated_enum_serializes_none(options, expected):
    '''Serialize None as null or omit it according to the dump options.'''
    model = OptionalAnnotatedEnumModel(enum_t=None)
    assert model.model_dump(**options) == expected
    assert json.loads(model.model_dump_json(**options)) == expected


@pytest.mark.parametrize('options, include_enum', [
    ({}, False),
    ({'exclude_defaults': False}, True),
    ({'exclude_defaults': False, 'exclude_none': True}, False),
])
def test_optional_annotated_enum_rune_serializes_none(options, include_enum):
    '''Rune serialization must honor null handling while adding root metadata.'''
    model = OptionalAnnotatedEnumModel(enum_t=None)
    serialized = json.loads(model.rune_serialize(**options))
    assert '@type' in serialized
    if include_enum:
        assert serialized['enum_t'] is None
    else:
        assert 'enum_t' not in serialized

# EOF
