# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

'''complex types tests'''
import json
from collections.abc import Callable
from decimal import Decimal
from typing import Annotated

import pytest
from pydantic import ConfigDict, Field, ValidationError

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.metadata import KeyType, Reference, StrWithMeta, _BaseReference
from rune.runtime.object_builder import ObjectBuilder
from rune.runtime.reference_list import _ReferenceList


class CodeChild(BaseDataClass):
    _ALLOWED_METADATA = {'@key'}
    code: Annotated[StrWithMeta, StrWithMeta._serializer(), StrWithMeta._validator(('@scheme',))]
    codes: Annotated[list[StrWithMeta], StrWithMeta._serializer(), StrWithMeta._validator(('@scheme',))]


class CodeParent(BaseDataClass):
    child: Annotated[CodeChild, CodeChild._serializer(), CodeChild._validator(('@key',))]
    children: Annotated[list[CodeChild | _BaseReference], CodeChild._serializer(),
                        CodeChild._validator(('@key', '@ref'))]
    _KEY_REF_CONSTRAINTS = {'children': {'@ref'}}


@pytest.mark.parametrize('strict', [True, False])
def test_retained_children_report_stored_paths_without_mutating_graph(strict):
    model = CodeParent.rune_deserialize({
        'child': {'@key': 'c', 'code': 'X', 'codes': []},
        'children': [{'@ref': 'c'}, {'code': 'Y', 'codes': ['a', 'b']}],
    })
    child, other = model.children
    registry = model._get_object_map(KeyType.INTERNAL)
    child.__dict__['code'] = 'raw'
    list.__setitem__(other.codes, 1, 'raw')
    errors = model.validate_model(raise_exc=False, strict=strict)
    assert len(errors) == 1
    expected = [('child', 'code'), ('children', 1, 'codes', 1)]
    assert [e['loc'] for e in errors[0].errors()] == expected
    with pytest.raises(ValidationError) as failure:
        model.rune_serialize(strict=strict)
    assert [e['loc'] for e in failure.value.errors()] == expected
    assert model._get_object_map(KeyType.INTERNAL) is registry
    assert registry['c'] is model.child is model.children[0] is child
    assert child._get_rune_parent() is other._get_rune_parent() is model
    assert other.codes[0]._get_rune_parent() is other
    assert type(child.code) is type(other.codes[1]) is str


@pytest.mark.parametrize('strict', [True, False])
def test_retained_children_reject_invalid_metadata_list_shapes(strict):
    model = CodeParent(child=CodeChild(code='X', codes=[]),
                       children=[CodeChild(code='Y', codes=[])])
    model.child.codes = 'scalar'
    model.children[0].codes = {'@data': 'also a scalar'}
    for validate in (model.validate_attribs, model.rune_serialize):
        with pytest.raises(ValidationError) as failure:
            validate(strict=strict)
        assert [(e['loc'], e['type']) for e in failure.value.errors()] == [
            (('child', 'codes'), 'list_type'),
            (('children', 0, 'codes'), 'list_type'),
        ]


def test_retained_children_respect_list_and_item_nullability():
    class OptionalCodes(CodeChild):
        codes: Annotated[list[StrWithMeta | None] | None, StrWithMeta._serializer(),
                         StrWithMeta._validator(('@scheme',))] = None

    model = CodeParent(child=CodeChild(code='X', codes=[]),
                       children=[CodeChild(code='Y', codes=[]),
                                 OptionalCodes(code='Z'), OptionalCodes(code='W', codes=[None])])
    model.child.codes = None
    model.children[0].codes.append(None)
    error, = model.validate_attribs(raise_exc=False)
    assert [e['loc'] for e in error.errors()] == [('child', 'codes'), ('children', 0, 'codes', 0)]
    assert model.children[0].codes == [None]


def test_stored_and_schema_errors_are_reported_together():
    class Record(CodeChild):
        count: int
        other: Annotated[CodeChild, CodeChild._validator()]

    model = Record(code='X', codes=[], count=1, other=CodeChild(code='Y', codes=[]))
    model.code = 42
    model.count = 'wrong'
    model.other = 42
    error, = model.validate_model(raise_exc=False)
    expected = {
        ('code',): 'rune_metadata_type',
        ('count',): 'int_type',
        ('other',): 'Input Validation Error',
    }
    assert error.error_count() == len(expected)
    assert {e['loc']: e['type'] for e in error.errors()} == expected
    with pytest.raises(ValidationError) as failure:
        model.validate_attribs()
    assert failure.value.errors() == error.errors()


def test_stored_validation_skips_external_reference_edges():
    target = CodeChild(code='X', codes=[])
    model = CodeParent(child=CodeChild(code='Y', codes=[]), children=[Reference(target)])
    target.__dict__['code'] = 'raw'
    assert model.validate_attribs() == []
    assert target._get_rune_parent() is None


def test_stored_validation_guards_containment_cycles():
    class Node(BaseDataClass):
        child: Annotated[BaseDataClass | None, BaseDataClass._validator()] = None
        code: Annotated[StrWithMeta, StrWithMeta._validator(('@scheme',))]

    node = Node(code='ok')
    node.__dict__['child'] = node
    assert node.validate_attribs() == []
    node.__dict__['code'] = 'raw'
    error, = node.validate_attribs(raise_exc=False)
    assert [detail['loc'] for detail in error.errors()] == [('code',)]
    assert node.child is node


class CashFlow(BaseDataClass):
    '''test cashflow'''
    currency: str = Field(...,
                          description='currency',
                          min_length=3,
                          max_length=3)
    amount: Decimal = Field(..., description='payment amount', ge=0)


class DummyLoan(BaseDataClass):
    '''some more complex data structure'''
    loan: CashFlow = Field(..., description='loaned amount')
    repayment: CashFlow = Field(..., description='repaid amount')


class DummyLoan2(BaseDataClass):
    '''some more complex data structure'''
    loan: Annotated[CashFlow,
                    CashFlow._serializer(),
                    CashFlow._validator(allowed_meta=('@key', '@ref'))] = Field(
                        ..., description='loaned amount')
    repayment: Annotated[CashFlow,
                         CashFlow._serializer(),
                         CashFlow._validator(
                             allowed_meta=('@key', '@ref'))] = Field(
                                 ..., description='repaid amount')


class OptionalLoan(BaseDataClass):
    '''Optional complex type with the validator outside the nullable type.'''
    loan: Annotated[CashFlow | None,
                    CashFlow._serializer(),
                    CashFlow._validator(('@key',))] = Field(
                        None, validate_default=True)


class OptionalLoanBook(BaseDataClass):
    '''Optional list with a validator around the entire field type.'''
    loans: Annotated[list[CashFlow] | None,
                     CashFlow._serializer(),
                     CashFlow._validator()] = Field(None, validate_default=True)


class ReferenceLoanBook(BaseDataClass):
    '''Generated reference fields accepting inline cash flows and reference tokens.'''
    refd: Annotated[CashFlow | _BaseReference | None,
                    CashFlow._serializer(), CashFlow._validator(('@key', '@ref'))] = None
    refs: Annotated[list[CashFlow | _BaseReference | None],
                    CashFlow._serializer(), CashFlow._validator(('@key', '@ref'))] = Field(
                        ..., min_length=1, max_length=2)
    _KEY_REF_CONSTRAINTS = {'refd': {'@ref'}, 'refs': {'@ref'}}


class KeyedEntity(BaseDataClass):
    '''Key-bearing value from the metadata reuse reproduction in issue #15.'''
    model_config = ConfigDict(defer_build=True)
    _ALLOWED_METADATA = {'@key', '@key:external'}
    number: int


class ReferenceEntityHolder(BaseDataClass):
    '''A field accepting an inline entity or an explicit reference.'''
    model_config = ConfigDict(defer_build=True)
    bar: Annotated[
        KeyedEntity | _BaseReference,
        KeyedEntity._serializer(),
        KeyedEntity._validator(('@key', '@key:external', '@ref', '@ref:external')),
    ]
    _KEY_REF_CONSTRAINTS = {'bar': {'@ref', '@ref:external'}}


class PlainEntityHolder(BaseDataClass):
    '''A metadata-validated field that does not allow references.'''
    model_config = ConfigDict(defer_build=True)
    bar: Annotated[
        KeyedEntity,
        KeyedEntity._serializer(),
        KeyedEntity._validator(('@key', '@key:external')),
    ]


class PlainEntityList(BaseDataClass):
    '''A list with the same metadata restrictions as the plain scalar field.'''
    model_config = ConfigDict(defer_build=True)
    bars: Annotated[
        list[KeyedEntity],
        KeyedEntity._serializer(),
        KeyedEntity._validator(('@key', '@key:external')),
    ]


@pytest.fixture(params=['direct', 'deferred'])
def bounded_loan_book(request):
    '''Use both standalone annotations and the generator's bundled updates.'''
    annotations = {
        'loan': CashFlow | None,
        'loans': list[CashFlow | None],
    }
    if request.param == 'direct':
        class LoanBook(BaseDataClass):
            loan: Annotated[CashFlow | None, CashFlow._serializer(), CashFlow._validator()] = None
            loans: Annotated[list[CashFlow | None], CashFlow._serializer(), CashFlow._validator()] = Field(
                ..., min_length=1, max_length=2)
    else:
        class LoanBook(BaseDataClass):
            model_config = ConfigDict(defer_build=True)
            loan: None = None
            loans: None = Field(..., min_length=1, max_length=2)

        for name, annotation in annotations.items():
            metadata = [CashFlow._serializer(), CashFlow._validator()]
            LoanBook.model_fields[name].annotation = annotation
            LoanBook.model_fields[name].metadata += metadata
            LoanBook.__annotations__[name] = Annotated[annotation, *metadata]
        LoanBook.model_rebuild(force=True)
    return LoanBook


@pytest.fixture(params=[
    pytest.param(lambda cls, data: cls(**data), id='constructor'),
    pytest.param(lambda cls, data: cls.model_validate(data), id='model_validate'),
    pytest.param(lambda cls, data: cls.model_validate_json(json.dumps(data)),
                 id='model_validate_json'),
    pytest.param(lambda cls, data: cls.rune_deserialize(data),
                 id='rune_deserialize'),
])
def load_model(request):
    '''Exercise the public construction and deserialization entry points.'''
    return request.param


@pytest.mark.parametrize('data', [{}, {'loan': None}])
def test_optional_complex_type_accepts_none(load_model, data):
    '''Accept None and validated defaults for nullable complex fields.'''
    model = load_model(OptionalLoan, data)
    assert model.loan is None


@pytest.mark.parametrize('data', [{}, {'loan': None}])
def test_required_complex_type_rejects_none(load_model, data):
    '''Required complex fields must reject both missing values and None.'''
    data = {'repayment': {'currency': 'EUR', 'amount': '101'}} | data
    with pytest.raises(ValidationError) as error:
        load_model(DummyLoan2, data)
    assert error.value.errors()[0]['loc'] == ('loan',)


def test_optional_complex_type_retains_metadata(load_model):
    '''Non-null complex values must retain their values and metadata.'''
    model = load_model(OptionalLoan, {
        'loan': {'@key': 'loan-1', 'currency': 'EUR', 'amount': '100'},
    })
    assert isinstance(model.loan, CashFlow)
    assert model.loan.currency == 'EUR'
    assert model.loan.amount == Decimal(100)
    assert model.loan.get_meta('key') == 'loan-1'


@pytest.mark.parametrize('data', [{}, {'loans': None}])
def test_optional_complex_list_accepts_none(load_model, data):
    '''Accept None for an optional list without accepting nullable elements.'''
    model = load_model(OptionalLoanBook, data)
    assert model.loans is None


@pytest.mark.parametrize('values', [
    [],
    [{'currency': 'EUR', 'amount': '100'}],
])
def test_optional_complex_list_accepts_values(load_model, values):
    '''Continue to deserialize empty and populated lists of complex types.'''
    model = load_model(OptionalLoanBook, {'loans': values})
    assert isinstance(model.loans, list)
    assert len(model.loans) == len(values)
    for loan in model.loans:
        assert isinstance(loan, CashFlow)
        assert loan.currency == 'EUR'
        assert loan.amount == Decimal(100)


def test_complex_list_rejects_none_elements(load_model):
    '''A nullable list of non-nullable objects must reject None elements.'''
    with pytest.raises(ValidationError):
        load_model(OptionalLoanBook, {'loans': [None]})


@pytest.mark.parametrize('field_name, value', [
    pytest.param('loans', [], id='too-short'),
    pytest.param('loans', [{'currency': 'EUR', 'amount': '1'}] * 3, id='too-long'),
    pytest.param('loans', {'currency': 'EUR', 'amount': '1'}, id='object-in-list-field'),
    pytest.param('loans', [[{'currency': 'EUR', 'amount': '1'}]], id='nested-list'),
    pytest.param('loan', [{'currency': 'EUR', 'amount': '1'}], id='list-in-scalar-field'),
    pytest.param('loan', [], id='empty-list-in-scalar-field'),
])
def test_complex_fields_enforce_structure(load_model, bounded_loan_book, field_name, value):
    '''Rune metadata adapters must retain the field's shape and cardinality.'''
    data = {'loans': [{'currency': 'EUR', 'amount': '1'}], field_name: value}

    with pytest.raises(ValidationError):
        load_model(bounded_loan_book, data)


def test_complex_list_reports_all_invalid_items(load_model, bounded_loan_book):
    '''Each invalid value keeps its index and the name of the failing field.'''
    data = {'loans': [{'currency': 'EURO', 'amount': '1'}, {'currency': 'USD', 'amount': '-1'}]}
    with pytest.raises(ValidationError) as error:
        load_model(bounded_loan_book, data)

    assert [(e['loc'], e['type']) for e in error.value.errors()] == [
        (('loans', 0, 'currency'), 'string_too_long'),
        (('loans', 1, 'amount'), 'greater_than_equal'),
    ]


def test_bounded_complex_list_round_trip(bounded_loan_book):
    '''Both items at the upper bound survive Rune validation and serialization.'''
    loans = [{'currency': 'EUR', 'amount': '1'}, {'currency': 'USD', 'amount': '2'}]
    model = bounded_loan_book.rune_deserialize({'loans': loans})

    assert json.loads(model.rune_serialize())['loans'] == loans


def test_complex_list_accepts_declared_nullable_items(load_model, bounded_loan_book):
    '''Item nullability belongs to the list schema rather than the model decoder.'''
    model = load_model(bounded_loan_book, {'loans': [None]})

    assert model.loans == [None]
    assert model.model_dump()['loans'] == [None]
    assert model.validate_model() == []


def test_complex_fields_keep_subtypes_with_container_validation(bounded_loan_book):
    '''Checking structure must not rebuild a subtype as its declared parent.'''
    class DetailedCashFlow(CashFlow):
        detail: str

    loan = DetailedCashFlow(currency='EUR', amount=1, detail='subtype value')
    model = bounded_loan_book(loan=loan, loans=[loan])

    assert model.loan is loan
    assert model.loans[0] is loan
    assert model.loans[0].detail == 'subtype value'
    assert model.validate_model() == []


@pytest.mark.parametrize('count', [0, 3])
def test_complex_field_revalidation_enforces_cardinality(bounded_loan_book, count):
    '''An invalid assignment must still fail explicit validation and serialization.'''
    model = bounded_loan_book(loans=[CashFlow(currency='EUR', amount=1)])
    model.loans = model.loans * count

    with pytest.raises(ValidationError):
        model.validate_model()
    with pytest.raises(ValidationError):
        model.rune_serialize()


@pytest.mark.parametrize('count, error_type', [(0, 'too_short'), (3, 'too_long')])
def test_reference_list_enforces_cardinality(load_model, count, error_type):
    '''Every reference counts, even if several entries share one target.'''
    data = {'refd': {'@key': 'loan', 'currency': 'EUR', 'amount': '1'}, 'refs': [{'@ref': 'loan'}] * count}
    with pytest.raises(ValidationError) as error:
        load_model(ReferenceLoanBook, data)

    assert [(e['loc'], e['type']) for e in error.value.errors()] == [(('refs',), error_type)]


@pytest.mark.parametrize('count', [0, 3])
def test_reference_list_revalidation_enforces_cardinality(count):
    '''Changing a resolved reference list must preserve the field's bounds.'''
    model = ReferenceLoanBook.rune_deserialize({
        'refd': {'@key': 'loan', 'currency': 'EUR', 'amount': '1'},
        'refs': [{'@ref': 'loan'}],
    })
    model.refs = model.refs * count

    with pytest.raises(ValidationError):
        model.validate_model()
    with pytest.raises(ValidationError):
        model.rune_serialize()
    with pytest.raises(ValidationError):
        ObjectBuilder(ReferenceLoanBook, refs=model.refs).to_model()


def test_bounded_reference_list_round_trip():
    '''A forward reference and its inline target retain distinct occurrences.'''
    refs = [{'@ref': 'loan'}, {'@key': 'loan', 'currency': 'EUR', 'amount': '1'}]
    model = ReferenceLoanBook.rune_deserialize({'refs': refs})

    assert isinstance(model.refs, _ReferenceList)
    assert model.refs[0] is model.refs[1]
    assert model.resolve_ref_key('refs', 0) == 'loan'
    assert model.resolve_ref_key('refs', 1) is None
    assert json.loads(model.rune_serialize())['refs'] == refs


def test_reference_fields_report_only_the_invalid_inline_values(load_model):
    '''Report the actual field and list index without Pydantic union branch labels.'''
    invalid = {'currency': 'EURO', 'amount': '1'}
    with pytest.raises(ValidationError) as error:
        load_model(ReferenceLoanBook, {'refd': invalid, 'refs': [None, invalid]})

    assert [(e['loc'], e['type']) for e in error.value.errors()] == [
        (('refd', 'currency'), 'string_too_long'),
        (('refs', 1, 'currency'), 'string_too_long'),
    ]


def test_reference_fields_reject_bare_reference_markers():
    '''A _BaseReference instance has neither a target nor a resolvable key.'''
    with pytest.raises(ValidationError) as error:
        ReferenceLoanBook(refd=_BaseReference(), refs=[_BaseReference()])

    assert [e['loc'] for e in error.value.errors()] == [('refd',), ('refs', 0)]


def test_reference_fields_reject_dangling_tokens_on_revalidation():
    '''Allow staged resolution on input, then reject tokens that remain unresolved.'''
    missing = {'@ref': 'missing'}
    model = ReferenceLoanBook.model_validate({'refd': missing, 'refs': [missing]})

    with pytest.raises(ValidationError) as error:
        model.validate_model()
    assert [e['loc'] for e in error.value.errors()] == [('refd',), ('refs', 0)]
    with pytest.raises(ValidationError):
        model.rune_serialize()


def test_reference_fields_resolve_and_round_trip(load_model):
    '''The scalar can refer forward to a keyed list item alongside a nullable item.'''
    data = {'refd': {'@ref': 'loan'}, 'refs': [None, {'@key': 'loan', 'currency': 'EUR', 'amount': '1'}]}
    model = load_model(ReferenceLoanBook, data)

    assert model.refd is model.refs[1]
    assert model.validate_model() == []
    assert model.model_dump(mode='json') == data


def test_complex_validator_rejects_mismatched_field_at_schema_build():
    '''A validator for another model cannot silently lose Rune metadata.'''
    with pytest.raises(TypeError, match=r'CashFlow\._validator\(\).*KeyedEntity'):
        class WrongHolder(BaseDataClass):
            item: Annotated[KeyedEntity, CashFlow._validator()]


def test_complex_validator_rejects_mismatched_deferred_list_on_rebuild():
    '''Check the completed annotation when the generator rebuilds a bundle.'''
    class DeferredHolder(BaseDataClass):
        model_config = ConfigDict(defer_build=True)
        items: None = None

    field = DeferredHolder.model_fields['items']
    field.annotation = list[KeyedEntity | _BaseReference | None]
    field.metadata.append(CashFlow._validator())
    with pytest.raises(TypeError, match=r'CashFlow\._validator\(\).*KeyedEntity'):
        DeferredHolder.model_rebuild(force=True)


def test_complex_type_preserves_subtype_identity():
    '''The adapter must not revalidate and replace existing subtype objects.'''
    class DetailedCashFlow(CashFlow):
        '''Cash flow with an additional subtype field.'''
        detail: str

    loan = DetailedCashFlow(currency='EUR', amount=100, detail='subtype value')
    model = OptionalLoan(loan=loan)
    assert model.loan is loan
    assert model.loan.detail == 'subtype value'
    assert model.loan._get_rune_parent() is model


@pytest.mark.parametrize('model_type, field_name', [
    (OptionalLoan, 'loan'),
    (OptionalLoanBook, 'loans'),
])
@pytest.mark.parametrize('options, include_null', [
    ({}, True),
    ({'exclude_none': True}, False),
    ({'exclude_defaults': True}, False),
])
def test_optional_complex_values_serialize_none(model_type, field_name,
                                               options, include_null):
    '''Null complex values and lists honor the public dump options.'''
    model = model_type(**{field_name: None})
    expected = {field_name: None} if include_null else {}

    assert model.model_dump(**options) == expected
    assert json.loads(model.model_dump_json(**options)) == expected
    written = json.loads(model.rune_serialize(**({'exclude_defaults': False} | options)))
    assert (field_name in written) == include_null


def test_create_loan_no_meta():
    '''tests the creation of a simple model - no meta'''
    model = DummyLoan(loan=CashFlow(currency='EUR', amount=100),
                      repayment=CashFlow(currency='EUR', amount=101))
    json_str = model.model_dump_json(exclude_unset=True)
    assert json_str


def test_create_loan_no_meta_exc():
    '''tests the creation of a simple model - no meta'''
    model = DummyLoan(loan=CashFlow(currency='EUR', amount=100),
                      repayment=CashFlow(currency='EUR', amount=101))
    with pytest.raises(ValueError):
        model.loan.set_meta(key='cf-1-1')  # pylint: disable=no-member


def test_create_loan_with_meta():
    '''tests the creation of a simple model with some meta'''
    model = DummyLoan2(loan=CashFlow(currency='EUR', amount=100),
                       repayment=CashFlow(currency='EUR', amount=101))
    model.loan.set_meta(key='cf-1-1')  # pylint: disable=no-member
    assert model.loan.get_meta('key') == 'cf-1-1'  # pylint: disable=no-member


def test_load_loan_with_meta():
    '''test load a simple model with json with some meta'''
    json_str = ('{"loan":{"@key":"cf-1-1","currency":"EUR","amount":"100"},'
                '"repayment":{"currency":"EUR","amount":"101"}}')
    model = DummyLoan2.model_validate_json(json_str)
    assert model.loan.get_meta('key') == 'cf-1-1'


def _assign_and_validate_entity(entity: KeyedEntity) -> KeyedEntity:
    holder = PlainEntityHolder(bar=KeyedEntity(number=2))
    holder.bar = entity
    holder.validate_attribs()
    return holder.bar


@pytest.mark.parametrize('load', [
    pytest.param(lambda entity: PlainEntityHolder(bar=entity).bar,
                 id='constructor'),
    pytest.param(lambda entity: PlainEntityHolder.model_validate({'bar': entity}).bar,
                 id='model_validate'),
    pytest.param(lambda entity: ObjectBuilder(PlainEntityHolder, bar=entity).to_model().bar,
                 id='object_builder'),
    pytest.param(lambda entity: PlainEntityList(bars=[entity]).bars[0],
                 id='list'),
    pytest.param(_assign_and_validate_entity, id='assignment_then_validation'),
])
def test_reuse_entity_after_reference_capable_field(
    load: Callable[[KeyedEntity], KeyedEntity],
) -> None:
    '''Empty reference slots must not invalidate reuse in a plain field (#15).'''
    entity = KeyedEntity(number=1)
    ReferenceEntityHolder(bar=entity)

    assert load(entity) is entity


def test_entity_reuse_in_reverse_order_remains_valid() -> None:
    '''Later reference-capable use must not invalidate an earlier holder.'''
    entity = KeyedEntity(number=1)
    plain = PlainEntityHolder(bar=entity)
    ReferenceEntityHolder(bar=entity)

    assert plain.validate_attribs() == []


def test_entity_reuse_retains_populated_allowed_metadata() -> None:
    '''Accept empty reference slots without discarding the entity's real key.'''
    entity = KeyedEntity(number=1)
    entity.set_external_key('entity-1')
    ReferenceEntityHolder(bar=entity)

    plain = PlainEntityHolder(bar=entity)

    assert plain.bar is entity
    assert plain.model_dump()['bar'] == {'@key:external': 'entity-1', 'number': 1}


def test_entity_reuse_retains_reference_permissions() -> None:
    '''A plain-field validation must keep an existing field reference-capable.'''
    entity = KeyedEntity(number=1)
    holder = ReferenceEntityHolder(bar=entity)
    PlainEntityHolder(bar=entity)

    reference = Reference(entity)
    holder.bar = reference

    assert holder.bar is entity
    assert holder.model_dump()['bar'] == {'@ref': reference.target_key}


def test_explicit_reference_reuse_preserves_target_identity() -> None:
    '''Explicit references must continue to expose their existing targets.'''
    entity = KeyedEntity(number=1)
    entity.set_external_key('entity-1')

    referenced = ReferenceEntityHolder(bar=Reference(entity))
    plain = PlainEntityHolder(bar=entity)

    assert referenced.bar is entity
    assert plain.bar is entity


def test_unset_metadata_is_compatible_with_a_plain_field() -> None:
    '''Treat None-valued metadata as unset even if its name is not allowed.'''
    entity = KeyedEntity(number=1)
    entity.set_meta(check_allowed=False, scheme=None)

    assert PlainEntityHolder(bar=entity).model_dump()['bar'] == {'number': 1}


@pytest.mark.parametrize('value', ['unexpected', '', 0, False])
def test_entity_reuse_rejects_disallowed_populated_metadata(value: object) -> None:
    '''Continue rejecting forbidden metadata values, including falsey values.'''
    entity = KeyedEntity(number=1)
    entity.set_meta(check_allowed=False, scheme=value)

    with pytest.raises(ValidationError, match='Allowed meta'):
        PlainEntityHolder(bar=entity)

# EOF
