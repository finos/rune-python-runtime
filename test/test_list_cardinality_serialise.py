'''Writing (0..*) attributes whose serializer wraps the whole list.

The generator places the serializer around the whole list, so `serialise`
receives all items in a single call. The corresponding field validation
tests are in test_list_cardinality_with_meta.py.
'''
import copy
import json
from enum import Enum
from typing import Annotated, ClassVar, Optional

import pytest
from pydantic import ConfigDict, Field, TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.cow import _rune_cow, _rune_unwrap
from rune.runtime.func_proxy import _rune_finalize_return
from rune.runtime.metadata import (
    KeyType,
    Reference,
    StrWithMeta,
    _BaseReference,
    _EnumWithMetaMixin,
    _UnresolvedReference,
)
from rune.runtime.metadata_list import _MetadataList
from rune.runtime.object_builder import ObjectBuilder
from rune.runtime.reference_list import _ReferenceList
from rune.runtime.utils import _rune_add_to_list, rune_sorted

NS = 'test_list_cardinality_serialise'

# The classes below are what rune-python-generator produces from this model,
# in the form used in a generated bundle, where each class sets _FQRTN and every
# attribute has the runtime's serializer and validator:
#
#   enum Colour:
#       Red
#       Blue
#
#   type Item:
#       name string (0..1)
#
#   type SpecialItem extends Item:
#       extra string (0..1)
#
#   type Party:
#       [metadata key]
#       name string (0..1)
#
#   type Holder:
#       items Item (0..*)
#       parties Party (0..*)
#       refs Party (0..*)
#           [metadata reference]
#       names string (0..*)
#           [metadata scheme]
#       colours Colour (0..*)
#           [metadata scheme]


class Colour(_EnumWithMetaMixin, Enum):
    BLUE = "Blue"
    RED = "Red"


class Item(BaseDataClass):
    model_config = ConfigDict(defer_build=True)
    _FQRTN: ClassVar[str] = f'{NS}.Item'
    name: Optional[str] = Field(None, description='')


class SpecialItem(Item):
    model_config = ConfigDict(defer_build=True)
    _FQRTN: ClassVar[str] = f'{NS}.SpecialItem'
    extra: Optional[str] = Field(None, description='')


class Party(BaseDataClass):
    model_config = ConfigDict(defer_build=True)
    _FQRTN: ClassVar[str] = f'{NS}.Party'
    _ALLOWED_METADATA = {'@key', '@key:external'}
    name: Optional[str] = Field(None, description='')


class Holder(BaseDataClass):
    model_config = ConfigDict(defer_build=True)
    _FQRTN: ClassVar[str] = f'{NS}.Holder'
    items: Annotated[Optional[list[Item | None]], Item._serializer(), Item._validator()] = Field(None, description='')
    parties: Annotated[Optional[list[Party | None]], Party._serializer(), Party._validator(('@key', '@key:external', '@key:scoped'))] = Field(None, description='')
    refs: Annotated[Optional[list[Party | _BaseReference | None]], Party._serializer(), Party._validator(('@key', '@key:external', '@key:scoped', '@ref', '@ref:external', '@ref:scoped'))] = Field(None, description='')
    names: Annotated[Optional[list[StrWithMeta | None]], StrWithMeta._serializer(), StrWithMeta._validator(('@scheme', ))] = Field(None, description='')
    colours: Annotated[Optional[list[Colour | None]], Colour._serializer(), Colour._validator(('@scheme', ))] = Field(None, description='')

    _KEY_REF_CONSTRAINTS = {
        'refs': {'@key', '@key:external', '@ref', '@ref:external', '@ref:scoped'}
    }


class NestedHolder(BaseDataClass):
    '''Reference lists can point to targets in a later sibling field.'''
    holders: list[Holder]
    parties: list[Annotated[Party, Party._serializer(), Party._validator(('@key:external',))]]


class Combined(BaseDataClass):
    '''Generated string list with id, reference and scheme metadata.'''
    model_config = ConfigDict(defer_build=True)
    codes: Annotated[
        Optional[list[StrWithMeta | _BaseReference | None]],
        StrWithMeta._serializer(),
        StrWithMeta._validator(('@ref', '@ref:external', '@key', '@key:external', '@scheme'))
    ] = Field(None, description='')
    _KEY_REF_CONSTRAINTS = {
        'codes': {'@ref', '@ref:external', '@key', '@key:external'}
    }


COMBINED_CODES = [
    {'@key:external': 'eur', '@scheme': 'ISO-4217', '@data': 'EUR'},
    {'@ref:external': 'eur'},
    {'@scheme': 'ISO-4217', '@data': 'GBP'},
]


@pytest.mark.parametrize('cow', [False, True])
def test_combined_scheme_and_reference_append(cow):
    source = Combined.rune_deserialize({'codes': COMBINED_CODES})
    assert json.loads(source.rune_serialize())['codes'] == COMBINED_CODES
    model = _rune_cow(source) if cow else source
    model.codes.append('USD')
    result = _rune_finalize_return(model)
    assert isinstance(result.codes[-1], StrWithMeta)
    written = result.rune_serialize()
    assert json.loads(written)['codes'] == COMBINED_CODES + [{'@data': 'USD'}]
    for current in (result, Combined.model_validate_json(written)):
        assert current.codes[0] is current.codes[1]
        assert current.codes[1].get_meta('scheme') == 'ISO-4217'
        assert current.get_object_by_key('eur', KeyType.EXTERNAL) is current.codes[0]
        assert all(value._get_rune_parent() is current for value in current.codes)
    if cow:
        assert source.codes[0] is source.codes[1]
        assert source.codes[0]._get_rune_parent() is source
        assert json.loads(source.rune_serialize())['codes'] == COMBINED_CODES


class BasicReferenceHolder(BaseDataClass):
    '''Primitive and enum lists use the same reference bookkeeping as objects.'''
    names: Annotated[list[StrWithMeta | _BaseReference], StrWithMeta._serializer(), StrWithMeta._validator(('@key', '@key:external', '@ref', '@ref:external'))] = Field(default_factory=list)
    colours: Annotated[list[Colour | _BaseReference], Colour._serializer(), Colour._validator(('@key', '@key:external', '@ref', '@ref:external'))] = Field(default_factory=list)
    _KEY_REF_CONSTRAINTS = {
        'names': {'@ref', '@ref:external'},
        'colours': {'@ref', '@ref:external'},
    }


@pytest.mark.parametrize('cls, field', [(Holder, 'names'), (Combined, 'codes')])
def test_metadata_list_mutations_and_copy(cls, field):
    model = cls(**{field: [{'@data': 'a', '@scheme': 'old'}]})
    values = getattr(model, field)
    assert type(values) is (_ReferenceList if cls is Combined else _MetadataList)
    values[-1] = 'b'
    assert values[0].get_meta('scheme') == 'old'
    values.insert(0, 'c')
    values.append('d')
    values.extend(iter(['e', None]))
    values += ['f']
    assert values == ['c', 'b', 'd', 'e', None, 'f']
    values[1:2] = ['g']
    assert all(v.get_meta('scheme') is None for v in values if v is not None)
    explicit = StrWithMeta('h', scheme='new')
    values[0] = explicit
    assert values[0] is explicit
    values[0] = StrWithMeta('i')
    assert values[0].get_meta('scheme') is None
    values.extend(values)
    assert len(values) == 12 and values[0] is values[6]
    for item in values:
        if item is not None:
            assert isinstance(item, StrWithMeta) and item._get_rune_parent() is model
    for other in (values[:], values.copy(), copy.copy(values), values * 2,
                  values + ['j'], ['j'] + values, copy.deepcopy(values)):
        assert type(other) is type(values)
        other.append('k')
        assert all(item is None or isinstance(item, StrWithMeta) for item in other)
    assert len(values) == 12
    assert model.validate_model() == []


def test_metadata_defaults_revalidation_and_list_assignment():
    class Defaults(BaseDataClass):
        names: Annotated[list[StrWithMeta], StrWithMeta._validator(('@scheme',))] = Field(
            default_factory=lambda: ['factory'])
        ordinary: list[str] = Field(default_factory=list)
        nested: list[Annotated[StrWithMeta, StrWithMeta._validator(('@scheme',))] | None] = Field(
            default_factory=list)

    model = Defaults()
    assert type(model.ordinary) is list
    assert isinstance(model.names[0], StrWithMeta)
    model.nested.extend(['inner', None])
    assert isinstance(model.nested[0], StrWithMeta) and model.nested[1] is None
    validated = Defaults.model_validate(model)
    assert validated.names is not model.names
    assert validated.names[0] is model.names[0]
    assert validated.names[0]._get_rune_parent() is model
    validated.names.append('after')
    assert validated.names[-1]._get_rune_parent() is validated
    assert model.names == ['factory']
    model.ordinary = model.names
    assert type(model.ordinary) is list
    source = Combined.rune_deserialize({'codes': COMBINED_CODES})
    model.names = source.codes[2:]
    assert type(model.names) is _MetadataList and model.names[0] is source.codes[2]
    assert source.codes[2]._get_rune_parent() is source
    with pytest.raises(ValueError, match='not allowed'):
        model.names = source.codes[1:2]
    with pytest.raises(ValueError, match='not allowed'):
        model.names.append(Reference(source.codes[0]))
    with pytest.raises(ValueError, match='populated metadata'):
        model.names = source.codes[:1]
    assert model.names == ['GBP']


@pytest.mark.parametrize('cow_source', [False, True])
@pytest.mark.parametrize('cow_destination', [False, True])
def test_add_reference_batch_preserves_occurrences(cow_source, cow_destination):
    origin = Combined.rune_deserialize({'codes': COMBINED_CODES})
    destination = Combined(codes=[])
    model = _rune_cow(destination) if cow_destination else destination
    source = _rune_cow(origin) if cow_source else origin
    _rune_add_to_list(model.codes, source.codes)
    result = _rune_finalize_return(model)
    assert result.codes[0] is result.codes[1] is origin.codes[0]
    assert result.codes is not origin.codes
    assert origin.codes[0]._get_rune_parent() is origin
    assert json.loads(result.rune_serialize())['codes'] == COMBINED_CODES
    if cow_destination:
        assert destination.codes == []


@pytest.mark.parametrize('bulk', [False, True])
def test_cow_incoming_reference_binds_to_detached_target(bulk):
    source = Combined.rune_deserialize({'codes': COMBINED_CODES})
    draft = _rune_cow(source)
    incoming = draft.codes[1:2] if bulk else Reference(draft.codes[0])
    _rune_add_to_list(draft.codes, incoming)
    result = _rune_finalize_return(draft)
    assert result.codes[-1] is result.codes[0] is result.codes[1]
    assert result.codes[0] is not source.codes[0]
    assert result.resolve_ref_key('codes', -1) == 'eur'
    assert len(source.codes) == 3


def test_cow_self_extension_uses_the_detached_list():
    source = Combined.rune_deserialize({'codes': COMBINED_CODES})
    draft = _rune_cow(source)
    _rune_add_to_list(draft.codes, draft.codes)
    result = _rune_finalize_return(draft)
    assert result.codes[0] is result.codes[1] is result.codes[3] is result.codes[4]
    assert result.codes[2] is result.codes[5]
    assert all(item._get_rune_parent() is result for item in result.codes)
    assert len(source.codes) == 3
    assert result.codes[0] is not source.codes[0]
    assert result.resolve_ref_key('codes', 3) is None
    assert result.resolve_ref_key('codes', 4) == 'eur'


def test_combined_reference_replacement_and_atomic_batch_permissions():
    model = Combined.rune_deserialize({'codes': COMBINED_CODES})
    target = model.codes[0]
    model.codes[1] = 'CAD'
    assert model.codes[1]._serialise_meta() == {}
    assert model.resolve_ref_key('codes', 1) is None
    model.codes[1] = Reference(target)
    model.codes.extend([target, Reference(target)])
    assert model.codes[3] is model.codes[4] is target
    assert model.resolve_ref_key('codes', 3) is None
    assert model.resolve_ref_key('codes', 4) == 'eur'
    before = model.rune_serialize()
    new = StrWithMeta('new')
    with pytest.raises(ValueError, match='populated metadata'):
        model.codes[1:] = [new, Reference(target), StrWithMeta('bad', key_scoped='no')]
    assert new._get_rune_parent() is None
    with pytest.raises(TypeError, match='Incompatible types'):
        model.codes.extend(['new', Reference(Party(name='bad'))])
    assert model.rune_serialize() == before
    model.codes[1:3] = model.codes[3:]
    assert model.codes[1] is model.codes[2] is target
    assert model.resolve_ref_key('codes', 1) is None
    assert model.resolve_ref_key('codes', 2) == 'eur'


def test_combined_default_factory_and_staged_references():
    model = BasicReferenceHolder()
    model.names.append('X')
    model.colours += ['Blue', Colour.RED]
    assert isinstance(model.names[0], StrWithMeta)
    assert model.colours[0].enum_instance is Colour.BLUE
    assert model.colours[1].enum_instance is Colour.RED
    assert json.loads(model.rune_serialize())['names'] == [{'@data': 'X'}]
    combined = Combined.rune_deserialize({'codes': COMBINED_CODES})
    combined.codes.append(_UnresolvedReference({'@ref:external': 'eur'}))
    combined.resolve_references()
    assert combined.codes[-1] is combined.codes[0]
    assert combined.resolve_ref_key('codes', -1) == 'eur'


@pytest.mark.parametrize('token', [_BaseReference(), _UnresolvedReference({'@ref': 'missing'})])
def test_stored_tokens_cannot_pass_through_reference_union(token):
    model = Combined(codes=['X'])
    model.codes.append(token)
    with pytest.raises(ValidationError) as error:
        model.validate_attribs(strict=False)
    assert [e['loc'] for e in error.value.errors()] == [('codes', 1)]
    assert model.codes[1] is token


def test_invalid_stored_item_reports_one_error_across_reference_union():
    model = Combined(codes=['X'])
    model.codes.append(42)
    error, = model.validate_attribs(raise_exc=False)
    assert [(e['loc'], e['type']) for e in error.errors()] == [(('codes', 1), 'rune_metadata_type')]


def test_bare_reference_marker_is_also_invalid_on_input():
    with pytest.raises(ValidationError, match='Unbound Rune reference'):
        Combined(codes=[_BaseReference()])


def test_scalar_reference_replacement_does_not_inherit_target_scheme():
    class Single(BaseDataClass):
        code: Annotated[StrWithMeta | _BaseReference, StrWithMeta._serializer(),
                        StrWithMeta._validator(('@scheme', '@ref:external'))]
        _KEY_REF_CONSTRAINTS = {'code': {'@ref:external'}}

    owner = Combined.rune_deserialize({'codes': COMBINED_CODES})
    model = Single(code='inline')
    model.code = Reference(owner.codes[0])
    with pytest.raises(ValueError, match='populated metadata'):
        model.code = StrWithMeta('bad', key='forbidden')
    assert model.resolve_ref_key('code') == 'eur'
    assert model.code is owner.codes[0]
    model.code = 'USD'
    assert model.resolve_ref_key('code') is None
    assert json.loads(model.rune_serialize())['code'] == {'@data': 'USD'}
    assert owner.codes[0]._get_rune_parent() is owner


@pytest.mark.parametrize('attribute, value', [
    pytest.param('items', [{'name': 'A'}, {'name': 'B'}], id='objects'),
    pytest.param('parties', [{'@key:external': 'p1', 'name': 'A'}], id='objects-with-keys'),
    pytest.param('names',
                 [{'@scheme': 'http://a', '@data': 'x'}, {'@scheme': 'http://b', '@data': 'y'}],
                 id='basic-with-metadata'),
    pytest.param('colours',
                 [{'@scheme': 'http://a', '@data': 'Red'}, {'@data': 'Blue'}],
                 id='enum-with-metadata'),
])
def test_write_list(attribute, value):
    '''a list is written item by item, each with its own metadata'''
    model = Holder.rune_deserialize({attribute: value}, validate_model=False)
    written = json.loads(model.rune_serialize(validate_model=False))
    assert written.get(attribute) == value


def test_write_empty_list():
    '''an empty list is written as an empty list'''
    written = json.loads(Holder(items=[]).rune_serialize(validate_model=False))
    assert written.get('items') == []


def test_write_absent_list():
    '''an absent list is not written'''
    written = json.loads(Holder().rune_serialize(validate_model=False))
    assert 'items' not in written


def test_write_null_lists():
    '''Pydantic skips the serializers for null whole-list values.'''
    expected = dict.fromkeys(('items', 'parties', 'refs', 'names', 'colours'))
    model = Holder(**expected)

    assert model.model_dump() == expected
    assert json.loads(model.model_dump_json()) == expected
    assert model.model_dump(exclude_none=True) == {}


def test_write_null_basic_list_item():
    '''Direct recursion preserves null list items without invoking a serializer.'''
    model = Holder(names=['x', None])

    assert json.loads(model.rune_serialize())['names'] == [{'@data': 'x'}, None]


def test_write_list_built_in_python():
    '''a list built in Python is written the same way'''
    written = json.loads(Holder(items=[Item(name='A')]).rune_serialize(validate_model=False))
    assert written.get('items') == [{'name': 'A'}]


def test_write_list_keeps_subtype():
    '''an item of a subtype is written with its @type'''
    model = Holder(items=[SpecialItem(name='A', extra='x')])
    written = json.loads(model.rune_serialize(validate_model=False))
    assert written.get('items') == [{'@type': f'{NS}.SpecialItem', 'name': 'A', 'extra': 'x'}]


@pytest.mark.parametrize('key_type', list(KeyType))
def test_resolved_list_references_round_trip(key_type):
    '''Resolve list entries before validation and preserve their reference tags.'''
    data = {'parties': [{key_type.rune_key_tag: 'p1', 'name': 'A'}],
            'refs': [{key_type.rune_ref_tag: 'p1'}]}

    model = Holder.rune_deserialize(data)

    assert model.refs[0] is model.parties[0]
    assert model.resolve_ref_key('refs', 0) == 'p1'
    model.resolve_references()
    assert model.refs[0] is model.parties[0]
    assert json.loads(model.rune_serialize())['refs'] == data['refs']


def test_nested_forward_list_reference_preserves_parent():
    '''Binding and revalidation must not turn reference edges into containment.'''
    model = NestedHolder.rune_deserialize({
        'holders': [{'refs': [{'@ref:external': 'p1'}, {'name': 'inline'}]}],
        'parties': [{'@key:external': 'p1', 'name': 'A'}],
    })

    assert model.holders[0].refs[0] is model.parties[0]
    assert model.parties[0]._get_rune_parent() is model
    assert model.holders[0].refs[1]._get_rune_parent() is model.holders[0]
    assert model.validate_model() == []
    assert model.parties[0]._get_rune_parent() is model
    assert json.loads(model.rune_serialize())['holders'][0]['refs'] == [
        {'@ref:external': 'p1'}, {'name': 'inline'},
    ]


def test_python_list_keeps_reference_and_inline_occurrences_distinct():
    '''Two occurrences of the same target can have different serialization.'''
    party = Party(name='A')
    model = Holder(parties=[party], refs=[Reference(party, 'p1'), party])

    assert model.refs[0] is model.refs[1] is party
    assert json.loads(model.rune_serialize())['refs'] == [
        {'@ref:external': 'p1'}, {'@key:external': 'p1', 'name': 'A'},
    ]


@pytest.mark.parametrize('wrapped', [False, True], ids=['list', 'cow_list'])
def test_container_validation_preserves_reference_occurrences(wrapped):
    '''A field adapter must retain occurrence metadata without model-level repair.'''
    party = Party(name='A')
    source = Holder(refs=[Reference(party, 'p1'), party])
    values = _rune_cow(source).refs if wrapped else source.refs
    adapter = TypeAdapter(Annotated[
        list[Party | None],
        Party._serializer(),
        Party._validator(('@key', '@key:external', '@key:scoped')),
        Field(min_length=1, max_length=2),
    ])

    validated = adapter.validate_python(values, strict=True)

    assert type(validated) is type(source.refs)
    assert validated is not source.refs
    assert validated[0] is validated[1] is party
    assert validated._reference_at(0) == source.refs._reference_at(0)
    assert validated._reference_at(1) is None
    overfull = _rune_cow(source.refs * 2) if wrapped else source.refs * 2
    with pytest.raises(ValidationError):
        adapter.validate_python(overfull, strict=True)
    validated.pop()
    assert len(source.refs) == 2


@pytest.mark.parametrize('wrapped', [False, True], ids=['list', 'cow_list'])
def test_reference_list_reuses_existing_external_keys(wrapped):
    '''The generated list as-key pattern preserves targets and existing keys.'''
    parties = [Party(name='A'), Party(name='B')]
    for index, party in enumerate(parties):
        party.set_external_key(f'p{index}')
    before = [party._serialise_meta() for party in parties]
    values = _rune_cow(parties) if wrapped else parties

    model = Holder(parties=parties,
                   refs=[Reference(value) for value in values if value is not None])

    assert all(target is party for target, party in zip(model.refs, parties))
    assert json.loads(model.rune_serialize())['refs'] == [
        {'@ref:external': 'p0'}, {'@ref:external': 'p1'},
    ]
    assert [party._serialise_meta() for party in parties] == before


def test_unresolved_list_references_are_rejected():
    '''Staged dangling references may be retained, but cannot be serialized.'''
    model = Holder.model_validate({'refs': [{'@ref:external': 'missing'}]})
    model.resolve_references(ignore_dangling=True)

    assert isinstance(model.refs[0], _UnresolvedReference)
    with pytest.raises(KeyError, match='missing'):
        model.resolve_references()
    with pytest.raises(PydanticSerializationError, match='Unbound reference'):
        model.rune_serialize(validate_model=False)
    with pytest.raises(KeyError, match='missing'):
        Holder.rune_deserialize({'refs': [{'@ref:external': 'missing'}]},
                                validate_model=False)


def test_excluded_unresolved_reference_does_not_block_serialization():
    '''Only selected list entries must be serializable.'''
    model = Holder.model_validate({
        'refs': [{'@ref:external': 'missing'}, {'name': 'inline'}],
    })

    assert model.model_dump(include={'refs': {1}}) == {'refs': [{'name': 'inline'}]}
    assert model.model_dump(exclude={'refs'}) == {
        'items': None, 'parties': None, 'names': None, 'colours': None,
    }


def test_list_reference_checks_target_type_and_permissions():
    '''Reference tokens cannot bypass the field's type or reference permissions.'''
    class OtherParty(BaseDataClass):
        _ALLOWED_METADATA = {'@key'}

    class InternalHolder(Holder):
        _KEY_REF_CONSTRAINTS = {'refs': {'@ref'}}

    with pytest.raises(TypeError, match='Incompatible types'):
        Holder(refs=[Reference(OtherParty())])
    with pytest.raises(ValidationError, match='not allowed'):
        InternalHolder(refs=[Reference(Party(name='A'), 'p1')])
    with pytest.raises(ValidationError, match='not allowed for parties'):
        Holder(parties=[Reference(Party(name='A'), 'p1')])
    with pytest.raises(ValidationError, match='not allowed for parties'):
        Holder(parties=[{'@ref:external': 'p1'}])


@pytest.mark.parametrize('load', ['constructor', 'builder', 'validate'])
def test_transferred_references_require_destination_permissions(load):
    party = Party(name='A')
    source = Holder(refs=[Reference(party, 'p1')])
    with pytest.raises(ValidationError, match='not allowed for parties'):
        if load == 'constructor':
            Holder(parties=source.refs)
        elif load == 'builder':
            ObjectBuilder(Holder, parties=source.refs).to_model()
        else:
            Holder.model_validate({'parties': source.refs})
    assert source.refs[0] is party
    assert party._get_rune_parent() is None
    assert json.loads(source.rune_serialize())['refs'] == [{'@ref:external': 'p1'}]


@pytest.mark.parametrize('cow', [False, True])
def test_primitive_field_cannot_silently_strip_transferred_references(cow):
    class Plain(BaseDataClass):
        codes: list[str]

    source = Combined.rune_deserialize({'codes': COMBINED_CODES})
    values = _rune_cow(source).codes if cow else source.codes
    with pytest.raises(ValidationError, match='not allowed for codes'):
        Plain(codes=values)
    assert Plain(codes=values[:1]).codes == ['EUR']
    assert json.loads(source.rune_serialize())['codes'] == COMBINED_CODES


def test_reference_list_mutations_preserve_occurrence_metadata():
    '''Ordinary list operations move metadata with the original occurrence.'''
    party = Party(name='A')
    model = Holder(parties=[party], refs=[Reference(party, 'p1'), party])

    model.refs.reverse()
    model.refs.insert(0, Party(name='B'))
    del model.refs[0]
    model.refs.extend(model.refs[-1:])
    model.refs.sort(key=lambda item: item.name)
    assert json.loads(model.rune_serialize())['refs'] == [
        {'@key:external': 'p1', 'name': 'A'},
        {'@ref:external': 'p1'}, {'@ref:external': 'p1'},
    ]

    model.refs[1] = party
    assert model.resolve_ref_key('refs', 1) is None
    assert json.loads(model.rune_serialize())['refs'][1] == {
        '@key:external': 'p1', 'name': 'A',
    }


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('skip_none', [False, True])
def test_rune_sorted_preserves_reference_occurrences_and_input_order(reverse, skip_none):
    '''Sort a copy while retaining distinct inline/reference occurrences of one target.'''
    first = Party(name='A')
    second = Party(name='B')
    model = Holder(parties=[first, second], refs=[Reference(second, 'p-b'), first, Reference(first, 'p-a')])
    if skip_none:
        model.refs.insert(0, None)
        model.refs.insert(2, None)
        model.refs.append(None)
    before = json.loads(model.rune_serialize(validate_model=False))['refs']

    result = rune_sorted(model.refs, key=lambda party: party.name, reverse=reverse, skip_none=skip_none)

    assert type(result) is type(model.refs)
    assert result is not model.refs
    assert result[1 if reverse else 0] is first
    ascending = [
        {'@key:external': 'p-a', 'name': 'A'},
        {'@ref:external': 'p-a'},
        {'@ref:external': 'p-b'},
    ]
    expected = [ascending[2], ascending[0], ascending[1]] if reverse else ascending
    sorted_model = model.model_copy(update={'refs': result})
    assert json.loads(sorted_model.rune_serialize())['refs'] == expected
    assert json.loads(model.rune_serialize(validate_model=False))['refs'] == before
    result.pop()
    assert len(model.refs) == (6 if skip_none else 3)


def test_rune_sorted_key_error_keeps_source_reference_metadata():
    '''A failing key function does not change the input collection or its intent.'''
    party = Party(name='A')
    model = Holder(refs=[Reference(party, 'p1'), party])

    def failing_key(_):
        raise ValueError('cannot sort')

    with pytest.raises(ValueError, match='cannot sort'):
        rune_sorted(model.refs, key=failing_key)

    assert model.refs[0] is model.refs[1] is party
    assert json.loads(model.rune_serialize())['refs'] == [
        {'@ref:external': 'p1'}, {'@key:external': 'p1', 'name': 'A'},
    ]


@pytest.mark.parametrize('mutate_draft', [False, True])
@pytest.mark.parametrize('skip_none', [False, True])
def test_rune_sorted_cow_list_preserves_metadata_and_object_isolation(mutate_draft, skip_none):
    '''Sorted COW results keep proxies and reference flags from the current list.'''
    first = Party(name='A')
    second = Party(name='B')
    model = Holder(parties=[first, second], refs=[Reference(second, 'p-b'), first, Reference(first, 'p-a')])
    if skip_none:
        model.refs.insert(0, None)
        model.refs.insert(2, None)
        model.refs.append(None)
    draft = _rune_cow(model)
    if mutate_draft:
        draft.refs.append(Party(name='C'))

    result = rune_sorted(draft.refs, key=lambda party: party.name, skip_none=skip_none)

    assert type(result) is type(model.refs)
    assert result._reference_at(0) is None
    assert result._reference_at(1) == ('p-a', KeyType.EXTERNAL)
    assert result._reference_at(2) == ('p-b', KeyType.EXTERNAL)
    expected = [None, 'B', None, 'A', 'A', None] if skip_none else ['B', 'A', 'A']
    assert [party.name if party is not None else None for party in draft.refs] == expected + (['C'] if mutate_draft else [])
    result[1].name = 'Edited'
    unwrapped = _rune_unwrap(result)
    assert unwrapped[1].name == 'Edited'
    assert unwrapped._reference_at(1) == ('p-a', KeyType.EXTERNAL)
    assert first.name == 'A'
    assert len(model.refs) == (6 if skip_none else 3)


def test_rune_sorted_skip_none_keeps_reference_list_type_when_empty():
    '''Removing every entry still produces an independent reference list.'''
    model = Holder(refs=[])
    model.refs.extend([None, None])

    result = rune_sorted(model.refs, skip_none=True)

    assert type(result) is type(model.refs)
    assert result == []
    assert list(result._reference_items()) == []
    assert model.refs == [None, None]


@pytest.mark.parametrize('copy_kind', ['copy', 'slice', 'sorted', 'sorted-cow'])
def test_object_builder_preserves_copied_reference_list_metadata(copy_kind):
    '''Building a model retains distinct reference/inline occurrences after copying.'''
    first = Party(name='A')
    second = Party(name='B')
    source = Holder(refs=[Reference(second, 'p-b'), first, Reference(first, 'p-a')])
    before = json.loads(source.rune_serialize())['refs']
    if copy_kind == 'copy':
        copied = source.refs.copy()
    elif copy_kind == 'slice':
        copied = source.refs[:]
    else:
        values = _rune_cow(source).refs if copy_kind == 'sorted-cow' else source.refs
        copied = rune_sorted(values, key=lambda party: party.name, skip_none=True)
    expected = [before[1], before[2], before[0]] if copy_kind.startswith('sorted') else before
    builder = ObjectBuilder(Holder, refs=copied)

    normalized = builder.to_dict()['refs']
    result = builder.to_model()

    assert type(normalized) is type(copied)
    assert normalized is not copied
    assert json.loads(result.rune_serialize())['refs'] == expected
    assert result.refs[0 if copy_kind.startswith('sorted') else 1] is first
    assert json.loads(source.rune_serialize())['refs'] == before
    result.refs.pop()
    assert len(copied) == len(source.refs) == 3


def test_object_builder_normalizes_nested_builders_in_reference_lists():
    '''Preserving metadata still recursively materializes inline builder values.'''
    party = Party(name='A')
    source = Holder(refs=[Reference(party, 'p1'), party])
    before = json.loads(source.rune_serialize())['refs']
    copied = source.refs.copy()
    nested = ObjectBuilder(name='B')
    copied.append(nested)
    builder = ObjectBuilder(Holder, refs=copied)

    normalized = builder.to_dict()['refs']
    result = builder.to_model()

    assert type(normalized) is type(copied)
    assert normalized[-1] == {'name': 'B'}
    assert json.loads(result.rune_serialize())['refs'] == before + [{'name': 'B'}]
    assert copied[-1] is nested
    assert json.loads(source.rune_serialize())['refs'] == before


def test_reference_list_assignment_and_addition_preserve_metadata():
    '''Assignment owns its list storage; slices and runtime additions keep intent.'''
    party = Party(name='A')
    incoming = [Reference(party, 'p1')]
    model = Holder(parties=[party], refs=incoming)
    incoming.clear()
    model.refs = model.refs[:]
    _rune_add_to_list(model.refs, model.refs)
    model.refs.append(Reference(party, 'p1'))

    assert model.refs == [party, party, party]
    assert json.loads(model.rune_serialize())['refs'] == [{'@ref:external': 'p1'}] * 3
    model.refs = list(model.refs)
    assert all(model.resolve_ref_key('refs', index) is None for index in range(3))


def test_reference_list_repetition_and_slice_replacement():
    '''Repetition, concatenation and slice replacement preserve each occurrence.'''
    party = Party(name='A')
    model = Holder(parties=[party], refs=[Reference(party, 'p1'), party])
    model.refs *= 2
    model.refs.pop(1)
    model.refs[1:] = [] + model.refs[:1]
    model.refs += model.refs[:1]

    assert json.loads(model.rune_serialize())['refs'] == [{'@ref:external': 'p1'}] * 3
    model.refs.clear()
    assert json.loads(model.rune_serialize())['refs'] == []


@pytest.mark.parametrize('operation', ['insert', 'pop', 'imul', 'mul', 'rmul'])
def test_reference_list_accepts_index_protocol(operation):
    '''Index-like arguments must keep values and occurrence metadata aligned.'''
    class IndexValue:
        def __init__(self, value):
            self.value = value
            self.calls = 0

        def __index__(self):
            # A second conversion would select a different position or count.
            result = self.value + self.calls
            self.calls += 1
            return result

    party = Party(name='A')
    model = Holder(parties=[party], refs=[Reference(party, 'p1'), party])
    reference = {'@ref:external': 'p1'}
    inline = {'@key:external': 'p1', 'name': 'A'}
    index = IndexValue(0 if operation in ('insert', 'pop') else 2)

    if operation == 'insert':
        model.refs.insert(index, party)
        expected = [inline, reference, inline]
    elif operation == 'pop':
        assert model.refs.pop(index) is party
        expected = [inline]
    else:
        if operation == 'imul':
            model.refs *= index
        elif operation == 'mul':
            model.refs = model.refs * index
        else:
            model.refs = index * model.refs
        expected = [reference, inline] * 2

    assert index.calls == 1
    assert json.loads(model.rune_serialize())['refs'] == expected


@pytest.mark.parametrize('options, expected', [
    ({'exclude': {'refs'}}, None),
    ({'include': {'refs': {1}}}, [{'@ref:external': 'p1'}]),
    ({'exclude': {'refs': {0}}}, [{'@ref:external': 'p1'}]),
    ({'include': {'refs': {-1}}}, [{'@ref:external': 'p1'}]),
    ({'exclude_none': True}, [{'name': 'inline'}, {'@ref:external': 'p1'}]),
])
def test_list_reference_serialization_options(options, expected):
    '''Output filtering must retain the reference intent of the selected positions.'''
    party = Party(name='A')
    model = Holder(parties=[party], refs=[Party(name='inline'), Reference(party, 'p1')])

    assert json.loads(model.rune_serialize(**options)).get('refs') == expected


def test_list_references_survive_copy_and_cow():
    '''Copying and mutating a COW list must not change the source metadata.'''
    party = Party(name='A')
    model = Holder(parties=[party], refs=[Reference(party, 'p1')])
    clone = model.model_copy(deep=True)

    assert clone.refs[0] is clone.parties[0]
    assert clone.refs[0] is not party
    assert json.loads(clone.rune_serialize())['refs'] == [{'@ref:external': 'p1'}]

    draft = _rune_cow(model)
    draft.refs.append(Party(name='B'))
    written = json.loads(_rune_unwrap(draft).rune_serialize())
    assert written['refs'] == [{'@ref:external': 'p1'}, {'name': 'B'}]
    assert len(model.refs) == 1
    assert json.loads(model.rune_serialize())['refs'] == [{'@ref:external': 'p1'}]


def test_cow_target_edit_preserves_reference_occurrence():
    '''An internal COW child update retains reference intent and isolates the source.'''
    party = Party(name='A')
    model = Holder(parties=[party], refs=[Reference(party, 'p1')])
    draft = _rune_cow(model)

    draft.refs[0].name = 'B'

    assert party.name == 'A'
    assert _rune_unwrap(draft).refs[0].name == 'B'
    assert _rune_unwrap(draft).refs[0] is _rune_unwrap(draft).parties[0]
    assert json.loads(_rune_unwrap(draft).rune_serialize())['refs'] == [{'@ref:external': 'p1'}]


def test_cow_inline_edit_and_reverse_keep_canonical_reference_target():
    party = Party(name='A')
    source = Holder(refs=[party, Reference(party, 'p1')])
    draft = _rune_cow(source)
    draft.refs[0].name = 'B'
    draft.refs.reverse()
    result = _rune_finalize_return(draft)
    assert result.refs[0] is result.refs[1]
    assert result.refs[1].name == 'B'
    assert result.resolve_ref_key('refs', 0) == 'p1'
    assert result.resolve_ref_key('refs', 1) is None
    assert source.refs[0] is source.refs[1] is party
    assert source.resolve_ref_key('refs', 1) == 'p1'
    assert party.name == 'A'

    incoming = Party(name='C')
    draft.refs.append(incoming)
    draft.refs[-1].name = 'D'
    assert incoming.name == 'C'
    assert _rune_finalize_return(draft).refs[-1].name == 'D'


@pytest.mark.parametrize('attribute, value', [('names', 'A'), ('colours', 'Red')])
def test_basic_and_enum_reference_lists_round_trip(attribute, value):
    '''Reference entries are resolved before the basic or enum serializer runs.'''
    data = {attribute: [
        {'@key:external': 'target', '@data': value},
        {'@ref:external': 'target'},
    ]}

    model = BasicReferenceHolder.rune_deserialize(data)

    values = getattr(model, attribute)
    assert values[0] is values[1]
    assert model.model_dump(mode='json', exclude_unset=True) == data
    assert json.loads(model.rune_serialize())[attribute] == data[attribute]


@pytest.mark.parametrize('wrapped', [False, True], ids=['list', 'cow_list'])
def test_enum_reference_list_preserves_wrappers_and_occurrences(wrapped):
    '''Revalidating an enum list must retain each reference and its original target.'''
    data = {'colours': [{'@key:external': 'red', '@data': 'Red'}, {'@ref:external': 'red'}]}
    source = BasicReferenceHolder.rune_deserialize(data)
    values = _rune_cow(source).colours if wrapped else source.colours
    model = BasicReferenceHolder.model_validate({'colours': values}, strict=True)

    assert model.colours is not source.colours
    assert model.colours[0] is model.colours[1] is source.colours[0]
    assert model.resolve_ref_key('colours', 0) is None
    assert model.resolve_ref_key('colours', 1) == 'red'
    assert json.loads(model.rune_serialize(warnings='error'))['colours'] == data['colours']


def test_inherited_list_reference_constraints_and_overrides():
    '''New subclass constraints do not hide inherited fields' permissions.'''
    class ExtendedHolder(Holder):
        _KEY_REF_CONSTRAINTS = {'other': {'@ref'}}

    class OverriddenHolder(Holder):
        refs: list[Party | _BaseReference]
        _KEY_REF_CONSTRAINTS = {}

    party = Party(name='A')
    model = ExtendedHolder(parties=[party], refs=[Reference(party, 'p1')])
    assert model.refs[0] is party
    assert json.loads(model.rune_serialize())['refs'] == [{'@ref:external': 'p1'}]

    with pytest.raises(ValidationError, match='not allowed'):
        OverriddenHolder(parties=[party], refs=model.refs)


def test_list_reference_cycles_are_not_traversed():
    '''A list reference to its owner is neither containment nor embedded JSON.'''
    class CyclicHolder(BaseDataClass):
        _ALLOWED_METADATA = {'@key'}
        refs: Annotated[list[BaseDataClass | _BaseReference], BaseDataClass._serializer(), BaseDataClass._validator(('@ref',))]
        _KEY_REF_CONSTRAINTS = {'refs': {'@ref'}}

    model = CyclicHolder(refs=[])
    model.refs = [Reference(model)]
    model.resolve_references()
    model.resolve_references()

    assert model.refs[0] is model
    assert model._get_rune_parent() is None
    assert json.loads(model.rune_serialize())['refs'] == [{'@ref': model.get_meta('key')}]


def test_list_reference_aliases_and_bare_list_schema():
    '''Aliased fields with ordinary Pydantic list schemas retain their references.'''
    class BareHolder(BaseDataClass):
        parties: list[Party]
        refs: list[Party | _BaseReference] = Field(serialization_alias='references')
        _KEY_REF_CONSTRAINTS = {'refs': {'@ref:external'}}

    model = BareHolder.rune_deserialize({
        'parties': [{'@key:external': 'p1', 'name': 'A'}],
        'refs': [{'@ref:external': 'p1'}],
    })

    assert model.refs[0] is model.parties[0]
    assert model.model_dump(by_alias=True)['references'] == [{'@ref:external': 'p1'}]
    assert model.model_dump(exclude={'refs'}) == {'parties': [{'name': 'A'}]}


def test_reference_field_caches_follow_deferred_model_rebuild():
    '''A cached placeholder must not hide a reference field added by the generator.'''
    class DeferredHolder(BaseDataClass):
        parties: list[Party]
        refs: None = None
        _KEY_REF_CONSTRAINTS = {}

    DeferredHolder(parties=[])
    DeferredHolder.model_fields['refs'].annotation = list[Party | _BaseReference]
    DeferredHolder.__annotations__['refs'] = list[Party | _BaseReference]
    constraints = DeferredHolder.__private_attributes__['_KEY_REF_CONSTRAINTS'].default
    constraints['refs'] = {'@ref:external'}
    DeferredHolder.model_rebuild(force=True)

    model = DeferredHolder.rune_deserialize({
        'parties': [{'@key:external': 'p1', 'name': 'A'}],
        'refs': [{'@ref:external': 'p1'}],
    })
    assert model.refs[0] is model.parties[0]
    assert model.model_dump()['refs'] == [{'@ref:external': 'p1'}]

    # Rebuilding must invalidate cached permissions as well as field shapes.
    constraints.clear()
    DeferredHolder.model_rebuild(force=True)
    with pytest.raises(ValidationError, match='not allowed'):
        DeferredHolder(parties=[], refs=[Reference(Party(name='B'), 'p2')])


def test_rebuild_preserves_local_forward_reference_resolution():
    '''The cache-invalidating wrapper must preserve Pydantic's caller namespace.'''
    class DeferredContainer(BaseDataClass):
        child: 'LaterChild'

    class LaterChild(BaseDataClass):
        name: str

    DeferredContainer.model_rebuild()
    model = DeferredContainer(child={'name': 'A'})

    assert isinstance(model.child, LaterChild)
    assert model.child._get_rune_parent() is model


def test_public_resolution_registers_mutated_sibling_subtrees_first():
    '''New targets in a later branch must be registered before resolving earlier refs.'''
    class Groups(BaseDataClass):
        groups: list[NestedHolder]

    model = Groups.model_validate({'groups': [
        {'holders': [{'refs': [{'@ref:external': 'later'}]}], 'parties': []},
        {'holders': [], 'parties': []},
    ]})
    party = Party(name='Later')
    party.set_external_key('later')
    model.groups[1].parties.append(party)

    model.resolve_references()

    assert model.groups[0].holders[0].refs[0] is party
    assert party._get_rune_parent() is model.groups[1]
    model.resolve_references()
    assert model.validate_model() == []


def test_revalidation_preserves_shared_parents_and_copies_registry_dictionaries():
    '''Revalidation shares retained children without sharing registry dictionaries.'''
    model = Holder.rune_deserialize({
        'parties': [{'@key:external': 'p1', 'name': 'A'}],
        'refs': [{'@ref:external': 'p1'}],
    })

    validated = Holder.model_validate(model)

    assert validated is not model
    assert validated.parties[0] is model.parties[0]
    assert validated.refs[0] is model.parties[0]
    assert model.parties[0]._get_rune_parent() is model
    source_keys = model._get_object_map(KeyType.EXTERNAL)
    validated_keys = validated._get_object_map(KeyType.EXTERNAL)
    assert validated_keys is not source_keys
    assert validated_keys['p1'] is source_keys['p1']
    validated_keys['p2'] = Party(name='B')
    assert 'p2' not in source_keys


def test_reference_lists_keep_value_equality_and_first_equal_remove():
    '''Equality and remove follow normal list semantics, independently of reference intent.'''
    first = Party(name='A')
    second = Party(name='A')
    model = Holder(refs=[Reference(first, 'p1'), second])

    assert first is not second
    assert model.refs == [second, second]
    assert model.refs[:1] == model.refs[1:]

    model.refs.remove(second)

    assert model.refs[0] is second
    assert model.resolve_ref_key('refs', 0) is None
    assert json.loads(model.rune_serialize())['refs'] == [{'name': 'A'}]
