import itertools
import operator
import sys
import types
import typing
from collections import abc

import pydantic
from pydantic_core import core_schema

T = typing.TypeVar("T", bound=abc.Hashable)


class UniqueSeq(abc.Sequence[T]):
    """An immutable and hashable sequence of unique items.

    Items keep the order in which they first appear in the given iterable
    and later duplicates are dropped. Indexing with a slice returns a
    :class:`UniqueSeq`.

    Two instances are equal when they hold the same items in the same
    order. An instance is never equal to a tuple or a list.

    The operators ``|``, ``&``, ``-`` and ``^`` work as they do for sets,
    but keep the order of the items: first the items of the left operand,
    then, for ``|`` and ``^``, the new items of the right operand. Both
    operands must be instances of :class:`UniqueSeq`.

    The ordering operators ``<``, ``<=``, ``>`` and ``>=`` are not supported
    and raise :class:`TypeError`.

    Parameters
    ----------
    iterable
        Hashable items of the sequence, by default empty. If it is an
        instance of the class already, it is returned as it is.

    Raises
    ------
    TypeError
        Raised when ``iterable`` is not iterable or an item is not hashable.

    Examples
    --------
    >>> a = UniqueSeq([1, 2, 2, 3])
    >>> a
    UniqueSeq((1, 2, 3))
    >>> b = UniqueSeq([3, 2, 5])
    >>> a | b
    UniqueSeq((1, 2, 3, 5))
    >>> a & b
    UniqueSeq((2, 3))
    >>> a - b
    UniqueSeq((1,))
    >>> a ^ b
    UniqueSeq((1, 5))

    """

    __slots__ = ("_data",)
    _data: tuple[T, ...]

    def __new__(cls, iterable: abc.Iterable[T] = ()) -> typing.Self:
        if isinstance(iterable, cls):
            return iterable
        unique_iterable = dict.fromkeys(iterable)
        return cls._from_unique_iterable(unique_iterable)

    @classmethod
    def _from_unique_iterable(cls, iterable: abc.Iterable[T]) -> typing.Self:
        instance = super().__new__(cls)
        object.__setattr__(instance, "_data", tuple(iterable))
        return instance

    # general object
    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._data})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, UniqueSeq):
            return self._data == other._data
        return NotImplemented

    # immutable
    def __setattr__(self, name: str, value: object) -> typing.NoReturn:
        raise AttributeError(f"'{type(self).__name__}' object is immutable")

    def __delattr__(self, name: str) -> typing.NoReturn:
        raise AttributeError(f"'{type(self).__name__}' object is immutable")

    # hashable
    def __hash__(self) -> int:
        return hash(self._data)

    # sequence
    def __len__(self) -> int:
        return len(self._data)

    @typing.overload
    def __getitem__(self, index: int) -> T: ...
    @typing.overload
    def __getitem__(self, index: slice) -> typing.Self: ...
    def __getitem__(self, index: int | slice) -> T | typing.Self:
        if isinstance(index, slice):
            return type(self)._from_unique_iterable(self._data[index])
        return self._data[index]

    def __contains__(self, item: object) -> bool:
        return item in self._data

    def __iter__(self) -> abc.Iterator[T]:
        return iter(self._data)

    def __reversed__(self) -> abc.Iterator[T]:
        return reversed(self._data)

    def count(self, value: object) -> int:
        return int(value in self._data)

    def index(
        self, value: object, start: int = 0, stop: int = sys.maxsize
    ) -> int:
        return self._data.index(value, start, stop)

    # set-like
    def __or__(self, other: object) -> typing.Self:
        if not isinstance(other, UniqueSeq):
            return NotImplemented
        self_set = set(self._data)
        return type(self)._from_unique_iterable(
            itertools.chain(
                self._data,
                itertools.filterfalse(self_set.__contains__, other._data),
            )
        )

    def __and__(self, other: object) -> typing.Self:
        if not isinstance(other, UniqueSeq):
            return NotImplemented
        other_set = set(other._data)
        return type(self)._from_unique_iterable(
            filter(other_set.__contains__, self._data)
        )

    def __sub__(self, other: object) -> typing.Self:
        if not isinstance(other, UniqueSeq):
            return NotImplemented
        other_set = set(other._data)
        return type(self)._from_unique_iterable(
            itertools.filterfalse(other_set.__contains__, self._data)
        )

    def __xor__(self, other: object) -> typing.Self:
        if not isinstance(other, UniqueSeq):
            return NotImplemented
        self_set, other_set = set(self._data), set(other._data)
        return type(self)._from_unique_iterable(
            itertools.chain(
                itertools.filterfalse(other_set.__contains__, self._data),
                itertools.filterfalse(self_set.__contains__, other._data),
            )
        )

    # pickle
    def __reduce__(
        self,
    ) -> tuple[
        abc.Callable[[abc.Iterable[T]], typing.Self], tuple[tuple[T, ...]]
    ]:
        return (type(self)._from_unique_iterable, (self._data,))

    # generic
    def __class_getitem__(cls, item: typing.Any) -> types.GenericAlias:
        if isinstance(item, tuple) and len(item) != 1:
            raise TypeError(
                f"Wrong number of parameters for '{cls.__name__}', "
                f"actual {len(item)}, expected 1"
            )
        return super().__class_getitem__(item)

    # pydantic
    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: typing.Any, handler: pydantic.GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        item_schema = core_schema.any_schema()
        iterable_type = abc.Iterable[typing.Any]
        if args := typing.get_args(source):
            item_schema = handler.generate_schema(args[0])
            iterable_type = abc.Iterable[args[0]]
        iterable_schema = handler.generate_schema(iterable_type)
        ser_schema = core_schema.plain_serializer_function_ser_schema(
            operator.attrgetter("_data"),
            return_schema=core_schema.tuple_schema(
                [item_schema], variadic_item_index=0
            ),
        )
        return core_schema.no_info_after_validator_function(
            cls, iterable_schema, serialization=ser_schema
        )
