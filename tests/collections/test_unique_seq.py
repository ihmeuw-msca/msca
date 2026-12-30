import copy
import pickle
from collections.abc import Hashable, Sequence

import pytest
from pydantic import BaseModel, ValidationError

from msca.collections import UniqueSeq


# All instances of Iterable[Hashable] should be accepted
@pytest.mark.parametrize(
    "x", [[1, 2, 3], (1, 2, 3), iter(["a", "b", "c", "c"])]
)
def test_new_success(x) -> None:
    a = UniqueSeq(x)
    assert len(a) == len(set(a))


# 1 is not iterable
# In [1, [1, 2, 3]], [1, 2, 3] is not hashable
@pytest.mark.parametrize("x", [1, [1, [1, 2, 3]]])
def test_new_failure(x) -> None:
    with pytest.raises(TypeError):
        _ = UniqueSeq(x)


# Items keep the order of their first appearance.
def test_new_keeps_first_appearance() -> None:
    assert list(UniqueSeq([3, 1, 3, 2, 1])) == [3, 1, 2]
    assert list(UniqueSeq()) == []


# An instance is returned as it is, same as tuple(tuple_instance).
def test_new_from_instance() -> None:
    a = UniqueSeq([1, 2, 3])
    assert UniqueSeq(a) is a


# UniqueSeq is a sequence and is hashable, but it is not a tuple.
def test_types() -> None:
    a = UniqueSeq([1, 2, 3])
    assert isinstance(a, Sequence)
    assert isinstance(a, Hashable)
    assert not isinstance(a, tuple)


# Two instances are equal when they have the same items in the same order.
# An instance is never equal to a tuple or a list, same as a list is never
# equal to a tuple.
def test_eq() -> None:
    a = UniqueSeq([1, 2, 3])
    assert a == UniqueSeq([1, 2, 2, 3])
    assert a != UniqueSeq([3, 2, 1])
    assert a != UniqueSeq([1, 2])
    assert a != (1, 2, 3)
    assert a != [1, 2, 3]


# Equal instances have the same hash, so they can be used in sets and as keys
# of dictionaries.
def test_hash() -> None:
    a, b = UniqueSeq([1, 2, 3]), UniqueSeq([1, 2, 3])
    assert hash(a) == hash(b)
    assert len({a, b, UniqueSeq([3, 2, 1])}) == 2
    assert {a: "a"}[b] == "a"


def test_immutable() -> None:
    a = UniqueSeq([1, 2, 3])
    with pytest.raises(AttributeError):
        a._data = (1, 2)
    with pytest.raises(AttributeError):
        a.other = 1
    with pytest.raises(AttributeError):
        del a._data
    with pytest.raises(TypeError):
        a[0] = 2


# UniqueSeq does not have the concate operation. Since UniqueSeq need to keep
# uniqueness, we cannot gauranttee the length of the result equal the the sum
# of the length of the two operands, and it can cause confusion and make the
# behavior unpredictable.
def test_add_failure() -> None:
    a = UniqueSeq([1, 2, 3])
    with pytest.raises(TypeError):
        _ = a + [1]
    with pytest.raises(TypeError):
        _ = a + a


# Same reason with concate operation above, there is no mul operation.
def test_mul_failure() -> None:
    a = UniqueSeq([1, 2, 3])
    with pytest.raises(TypeError):
        _ = a * 2
    with pytest.raises(TypeError):
        _ = 2 * a


# To make up the lack of add and mul operation, UniqueSeq has the set
# operations. They behave like the ones of set, and keep the order of the
# items, first the items from the left operand, then the items from the right
# operand.
@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        (lambda a, b: a | b, [1, 2, 3, 5]),
        (lambda a, b: b | a, [3, 2, 5, 1]),
        (lambda a, b: a & b, [2, 3]),
        (lambda a, b: b & a, [3, 2]),
        (lambda a, b: a - b, [1]),
        (lambda a, b: b - a, [5]),
        (lambda a, b: a ^ b, [1, 5]),
        (lambda a, b: b ^ a, [5, 1]),
    ],
)
def test_set_operations(operation, expected) -> None:
    a, b = UniqueSeq([1, 2, 3]), UniqueSeq([3, 2, 5])
    c = operation(a, b)
    assert isinstance(c, UniqueSeq)
    assert c == UniqueSeq(expected)


@pytest.mark.parametrize(
    "operation",
    [
        lambda a, b: a | b,
        lambda a, b: a & b,
        lambda a, b: a - b,
        lambda a, b: a ^ b,
    ],
)
def test_set_operations_with_empty(operation) -> None:
    a, empty = UniqueSeq([1, 2, 3]), UniqueSeq()
    assert operation(empty, empty) == empty
    assert operation(a, a) in (a, empty)


# Both operands of the set operations have to be instances of UniqueSeq. To
# use other iterables, convert them to UniqueSeq first.
@pytest.mark.parametrize("b", [[1, 2, 4], (1, 2, 4), {1, 2, 4}])
def test_set_operations_failure(b) -> None:
    a = UniqueSeq([1, 2, 3])
    for operation in [
        lambda x, y: x | y,
        lambda x, y: x & y,
        lambda x, y: x - y,
        lambda x, y: x ^ y,
    ]:
        with pytest.raises(TypeError):
            _ = operation(a, b)
        if not isinstance(b, set):
            with pytest.raises(TypeError):
                _ = operation(b, a)
    assert a | UniqueSeq(b) == UniqueSeq([1, 2, 3, 4])


# UniqueSeq does not have the ordering operations. A tuple compares item by
# item and a set tests for subset, and neither is clearly what is expected from
# a sequence of unique items.
@pytest.mark.parametrize(
    "b", [UniqueSeq([1, 2]), UniqueSeq([1, 2, 3]), (1, 2, 3), [1, 2, 3]]
)
def test_ordering_failure(b) -> None:
    a = UniqueSeq([1, 2, 3])
    for operation in [
        lambda x, y: x <= y,
        lambda x, y: x < y,
        lambda x, y: x >= y,
        lambda x, y: x > y,
    ]:
        with pytest.raises(TypeError):
            _ = operation(a, b)
        with pytest.raises(TypeError):
            _ = operation(b, a)


# Other common sequence operations.
# https://docs.python.org/3/library/stdtypes.html#common-sequence-operations
def test_other_common_seq_operations() -> None:
    s = UniqueSeq(range(10))
    # x in s
    assert 5 in s
    # x not in s
    assert 10 not in s
    # s[i]
    assert s[5] == 5
    assert s[-1] == 9
    with pytest.raises(IndexError):
        _ = s[10]
    # s[i:j], a slice is an instance of UniqueSeq
    assert s[3:6] == UniqueSeq([3, 4, 5])
    # s[i:j:k]
    assert s[2:8:2] == UniqueSeq([2, 4, 6])
    assert s[::-1] == UniqueSeq(range(9, -1, -1))
    # len(s)
    assert len(s) == 10
    # min(s)
    assert min(s) == 0
    # max(s)
    assert max(s) == 9
    # iter(s) and reversed(s)
    assert list(s) == list(range(10))
    assert list(reversed(s)) == list(range(9, -1, -1))
    # s.index(x[, i[, j]])
    assert s.index(5) == 5
    assert s.index(5, 2, 8) == 5
    with pytest.raises(ValueError):
        _ = s.index(10)
    with pytest.raises(ValueError):
        _ = s.index(5, 6)
    # s.count(x)
    assert s.count(5) == 1
    assert s.count(10) == 0


# repr of UniqueSeq
def test_repr() -> None:
    assert repr(UniqueSeq([1, 2, 3])) == "UniqueSeq((1, 2, 3))"
    assert repr(UniqueSeq([1])) == "UniqueSeq((1,))"
    assert repr(UniqueSeq()) == "UniqueSeq(())"
    assert str(UniqueSeq([1, 2, 3])) == "UniqueSeq((1, 2, 3))"


def test_copy_and_pickle() -> None:
    a = UniqueSeq([(1, 2), (3, 4)])
    for b in [copy.copy(a), copy.deepcopy(a), pickle.loads(pickle.dumps(a))]:
        assert isinstance(b, UniqueSeq)
        assert b == a


# UniqueSeq contains a generic type parameter and support type hinting.
# UniqueSeq can only accept one item type, similar to Iterable.
def test_single_item_type() -> None:
    with pytest.raises(TypeError):
        UniqueSeq[int, str]


# UniqueSeq item type can be None and instances of typing.Type,
# types.GenericAlias and types.UnionType, as long as they are hashable.
# None: UniqueSeq[None] can actually only have one instance UniqueSeq((None,))
# int: is instance of typing.Type
# tuple[int, str]: is instance of types.GenericAlias
# int | str: is instance of types.UnionType
# tuple[int, str] | None: is instance of types.UnionType
@pytest.mark.parametrize(
    "T", [None, int, tuple[int, str], int | str, tuple[int, str] | None]
)
def test_item_type_success(T) -> None:
    UniqueSeq[T]


# UniqueSeq is also compatible with pydantic Models
# pydantic.BaseModel will automatically parse the input
@pytest.mark.parametrize(
    "a",
    [[1, 2, 3], (1, 2, 3), iter([1, 2, 3]), ["1", 2, "3"], [1, 2, 2, 3]],
)
def test_pydantic_base_model_with_item_type_success(a) -> None:
    class TestModel(BaseModel):
        a: UniqueSeq[int]

    model = TestModel(a=a)
    assert isinstance(model.a, UniqueSeq)
    assert model.a == UniqueSeq([1, 2, 3])


# If the input item type does not match, pydantic will raise ValidationError
def test_pydantic_base_model_with_item_type_failure() -> None:
    class TestModel(BaseModel):
        a: UniqueSeq[int]

    # here tuple (1, 2) is not an instance of item type int
    with pytest.raises(ValidationError):
        _ = TestModel(a=[(1, 2), 1])


# The items of an instance of UniqueSeq are validated as well.
def test_pydantic_base_model_with_instance() -> None:
    class TestModel(BaseModel):
        a: UniqueSeq[int]

    model = TestModel(a=UniqueSeq([1, 2, 3]))
    assert model.a == UniqueSeq([1, 2, 3])

    with pytest.raises(ValidationError):
        _ = TestModel(a=UniqueSeq(["a", "b"]))


# When no item type is provided, pydantic will test if input is hashable
def test_pydantic_base_model_no_item_type() -> None:
    class TestModel(BaseModel):
        a: UniqueSeq

    model = TestModel(a=[1, "a", (2, 3)])
    assert isinstance(model.a, UniqueSeq)
    assert model.a == UniqueSeq([1, "a", (2, 3)])

    # list [1, 2] is not hashable
    with pytest.raises(TypeError):
        _ = TestModel(a=[[1, 2]])

    # One exception for this is that if we provide tuple[int, ...] as the item
    # type, it will convert the list to tuple and no error will be raised.
    class OtherTestModel(BaseModel):
        a: UniqueSeq[tuple[int, ...]]

    model = OtherTestModel(a=[[1, 2]])
    assert isinstance(model.a, UniqueSeq)
    assert model.a == UniqueSeq([(1, 2)])


# pydantic serializes UniqueSeq in the same way as tuple, to a tuple in the
# python mode and to an array in the json mode.
@pytest.mark.parametrize("item_type", [int, None])
def test_pydantic_base_model_serialization(item_type) -> None:
    class TestModel(BaseModel):
        a: UniqueSeq if item_type is None else UniqueSeq[item_type]

    model = TestModel(a=[1, 2, 2, 3])

    # serialization
    model_dict = model.model_dump()
    assert model_dict == {"a": (1, 2, 3)}
    assert model.model_dump(mode="json") == {"a": [1, 2, 3]}
    model_json = model.model_dump_json()
    assert model_json == '{"a":[1,2,3]}'

    # deserialization
    for other_model in [
        TestModel(**model_dict),
        TestModel.model_validate_json(model_json),
    ]:
        assert isinstance(other_model.a, UniqueSeq)
        assert other_model.a == UniqueSeq([1, 2, 3])
        assert other_model == model


def test_pydantic_base_model_json_schema() -> None:
    class TestModel(BaseModel):
        a: UniqueSeq[int]

    schema = TestModel.model_json_schema()
    assert schema["properties"]["a"]["type"] == "array"
    assert schema["properties"]["a"]["items"] == {"type": "integer"}
