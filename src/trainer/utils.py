"""Notebook helpers: see which global names use memory, and free it."""
import collections, gc, inspect, re, sys, traceback, types

import psutil
import torch

# names IPython puts in the user's globals, and its input/output history (_, __, _i, _i3, _3, _oh, ...)
_IPYTHON_NAMES = {'In', 'Out', 'exit', 'quit', 'get_ipython', 'open'}
_IPYTHON_HISTORY = re.compile(r'_{1,3}|_i{1,3}|_i?\d+|_[iod]h|_exit_code')
_LARGE = 1024  # python objects at least this big are tracked one by one, so sharing can be detected


def _format_bytes(n):
    for unit in ('B', 'KB', 'MB'):
        if n < 1024:
            return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1024
    return f'{n:.2f} GB'


def _ipython():
    # the running IPython shell, or None; never imports IPython itself
    module = sys.modules.get('IPython')
    return module.get_ipython() if module else None


def _is_code(obj):
    return isinstance(obj, (types.ModuleType, type)) or inspect.isroutine(obj)


def _variables(namespace):
    # names that hold data: no imports, functions, classes, dunders or IPython internals. 'Out' is included
    # when it isn't empty, because displayed results are a common reason memory isn't freed.
    names = [name for name, obj in namespace.items()
             if not (name in _IPYTHON_NAMES or _IPYTHON_HISTORY.fullmatch(name)
                     or name.startswith('__') or _is_code(obj))]
    shell = _ipython()
    if shell and namespace is shell.user_ns and namespace.get('Out'):
        names.append('Out')
    return names


def _measure(root, namespace):
    # ({block: (on_gpu, bytes)}, bytes in small python objects) for everything reachable from root. Blocks are
    # keyed by address, so views, tied weights and tensors sharing a numpy array's memory count once. Only
    # addresses are returned, never references, so the result doesn't keep anything alive.
    blocks, small = {}, 0
    seen = {id(namespace)}  # e.g. the IPython shell refers back to the globals
    stack = [root]
    while stack:
        obj = stack.pop()
        if torch.is_tensor(obj):
            # not in seen: .grad can return a temporary wrapper, whose id may be reused
            on_gpu = obj.device.type not in ('cpu', 'meta')
            try:
                storage = obj.untyped_storage()
                key, size = (str(obj.device), storage.data_ptr()), storage.nbytes()
            except (RuntimeError, NotImplementedError):  # e.g. sparse tensors have no single storage
                key, size = ('object', id(obj)), obj.numel() * obj.element_size()
            if size and obj.device.type != 'meta':
                blocks[key] = (on_gpu, size)
            if obj.is_leaf and obj.grad is not None:
                stack.append(obj.grad)
            continue
        if id(obj) in seen or _is_code(obj):
            continue
        seen.add(id(obj))

        package = type(obj).__module__.partition('.')[0]
        if package == 'numpy' and hasattr(obj, '__array_interface__') and hasattr(obj, 'base'):
            while type(obj.base).__module__.partition('.')[0] == 'numpy':  # a view: count the array it views
                obj = obj.base
            if obj.nbytes:
                blocks['cpu', obj.__array_interface__['data'][0]] = (False, obj.nbytes)
            continue
        try:
            size = sys.getsizeof(obj)
        except Exception:
            size = 0
        if size >= _LARGE:
            blocks['object', id(obj)] = (False, size)
        else:
            small += size
        if package == 'pandas':  # getsizeof already includes the data
            continue
        if isinstance(obj, dict):
            stack.extend(dict.values(obj))
        elif isinstance(obj, (list, tuple, set, frozenset, collections.deque)):
            stack.extend(obj)
        attributes = getattr(obj, '__dict__', None)  # modules, optimizers, dataloaders, Trainer, ...
        if isinstance(attributes, dict):
            stack.extend(attributes.values())
    return blocks, small


def _total(blocks, gpu):
    return sum(size for on_gpu, size in blocks.values() if on_gpu == gpu)


def _gpu_memory():
    # (bytes in live tensors, bytes held from the device including the cache), or None without a gpu in use
    if torch.cuda.is_available():
        if not torch.cuda.is_initialized():  # asking would open a CUDA context
            return None
        devices = range(torch.cuda.device_count())
        return (sum(torch.cuda.memory_allocated(i) for i in devices),
                sum(torch.cuda.memory_reserved(i) for i in devices))
    if torch.mps.is_available():
        return torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()
    return None


def _clear_last_exception():
    # an uncaught error's traceback keeps the local variables of every function it passed through
    pending, seen = [getattr(sys, 'last_exc', None), getattr(sys, 'last_value', None)], set()
    while pending:
        exc = pending.pop()
        if exc is None or id(exc) in seen:
            continue
        seen.add(id(exc))
        traceback.clear_frames(exc.__traceback__)
        exc.__traceback__ = None  # frames can also hold a cached copy of their locals, so drop them entirely
        pending += [exc.__cause__, exc.__context__]
    for name in ('last_exc', 'last_value', 'last_traceback', 'last_type'):
        if hasattr(sys, name):
            delattr(sys, name)
    shell = _ipython()
    if shell and getattr(shell.InteractiveTB, 'tb', None) is not None:  # IPython's own reference
        shell.InteractiveTB.tb = None


def _clear_output_history(shell):
    if not shell.displayhook.do_full_cache:  # output caching is turned off; flush would raise
        return
    shell.displayhook.flush()
    for name in ('_', '__', '___'):  # flush misses IPython's second reference to the latest results
        if name in shell.user_ns_hidden:
            shell.user_ns_hidden[name] = shell.user_ns.get(name, '')


def memory_usage(top=20, namespace=None):
    """Print how much memory each global variable uses, largest first.

    Counts the real tensor and array storage an object holds, including inside models (parameters, buffers and
    gradients), optimizers, dataloaders, Trainers and containers. Sizes of other python objects are approximate.
    Imports, functions and classes are left out. In a notebook, 'Out' is the history of displayed results.

    Names that share memory (e.g. a model and the Trainer that holds it) each show their full size and list each
    other under 'shared with'; the total counts shared memory once.

    Args:
        top: how many names to show; None shows all.
        namespace: dict of names to inspect. Default: the globals of the calling code.

    Example:
        >>> memory_usage()
        >>> memory_usage(top=None)
    """
    if namespace is None:
        namespace = sys._getframe(1).f_globals
    usage = {name: _measure(namespace[name], namespace) for name in _variables(namespace)}
    owners, everything = collections.defaultdict(list), {}
    for name, (blocks, _) in usage.items():
        everything.update(blocks)
        for key in blocks:
            owners[key].append(name)

    rows = []
    for name, (blocks, small) in usage.items():
        shared = list(dict.fromkeys(other for key in blocks for other in owners[key] if other != name))
        shared = ', '.join(shared[:3]) + (f' +{len(shared) - 3} more' if len(shared) > 3 else '')
        rows.append((name, type(namespace[name]).__name__, _total(blocks, False) + small, _total(blocks, True), shared))
    rows.sort(key=lambda row: row[2] + row[3], reverse=True)
    shown = rows if top is None else rows[:top]

    table = [('name', 'type', 'cpu', 'gpu', 'shared with')]
    table += [(name, kind, _format_bytes(cpu), _format_bytes(gpu) if gpu else '-', shared)
              for name, kind, cpu, gpu, shared in shown]
    cpu, gpu = _total(everything, False) + sum(small for _, small in usage.values()), _total(everything, True)
    table.append(('total', '', _format_bytes(cpu), _format_bytes(gpu) if gpu else '-', ''))
    w = [max(len(row[i]) for row in table) for i in range(4)]
    for row in table:
        print(f'{row[0]:<{w[0]}}  {row[1]:<{w[1]}}  {row[2]:>{w[2]}}  {row[3]:>{w[3]}}  {row[4]}'.rstrip())
    if len(shown) < len(rows):
        print(f'({len(rows) - len(shown)} smaller names not shown)')
    print(f'process memory: {_format_bytes(psutil.Process().memory_info().rss)}')
    if memory := _gpu_memory():
        print(f'gpu memory: {_format_bytes(memory[0])} in tensors, {_format_bytes(memory[1])} reserved')


def clear_memory(*names, all=False, namespace=None):
    """Delete global names and release unused memory, printing memory use before and after.

    Always runs the garbage collector, empties the cuda/mps cache and drops the last uncaught error's traceback,
    which can keep tensors alive after e.g. an out-of-memory error (so %debug won't work for it afterwards).

    Deleting a name only frees its memory if nothing else refers to it: a Trainer keeps its model, optimizer and
    dataloaders, so delete both. A note is printed when another global name still holds the memory.

    Args:
        *names: names to delete, as strings. Names that don't exist are reported and skipped. 'Out' clears a
            notebook's history of displayed results. With no names, nothing is deleted.
        all: delete every global variable and the notebook's output history. Keeps imported modules, functions,
            classes and names starting with an underscore. Other imported objects, such as constants, are deleted.
        namespace: dict to delete from. Default: the globals of the calling code.

    Example:
        >>> clear_memory('model', 'trainer')
        >>> clear_memory()          # only collect garbage and empty the cache
        >>> clear_memory(all=True)
    """
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"pass names as strings, e.g. clear_memory('model'), not {type(name).__name__} objects")
    if names and all:
        raise ValueError('pass either names or all=True, not both')
    if namespace is None:
        namespace = sys._getframe(1).f_globals
    shell = _ipython()
    if shell and namespace is not shell.user_ns:
        shell = None

    variables = _variables(namespace)
    if all:
        names = [name for name in variables if not name.startswith('_')]
    missing = [name for name in names if name not in namespace]
    names = [name for name in dict.fromkeys(names) if name in namespace]

    # compare before deleting, as addresses can be reused afterwards
    notes = []
    if names:
        kept = {name: _measure(namespace[name], namespace)[0] for name in variables if name not in names}
        for name in names:
            blocks = _measure(namespace[name], namespace)[0]
            held = {other: blocks.keys() & theirs.keys() for other, theirs in kept.items()}
            holders = [other for other, keys in held.items() if keys]
            if holders:
                size = sum(blocks[key][1] for key in set().union(*held.values()))
                notes.append(f"note: {_format_bytes(size)} of '{name}' is still held by {', '.join(holders)}")

    process = psutil.Process()
    cpu_before, gpu_before = process.memory_info().rss, _gpu_memory()
    for name in names:
        if name == 'Out' and shell:
            _clear_output_history(shell)
        else:
            namespace.pop(name)
    _clear_last_exception()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # does nothing if cuda hasn't been used
    elif torch.mps.is_available():
        torch.mps.synchronize()  # buffers still used by queued work can't be released
        torch.mps.empty_cache()
    cpu_after, gpu_after = process.memory_info().rss, _gpu_memory()

    if names:
        print(f"deleted: {', '.join(names)}")
    if missing:
        print(f"not found: {', '.join(missing)}")
    for note in notes:
        print(note)
    print(f'process memory: {_format_bytes(cpu_before)} -> {_format_bytes(cpu_after)}')
    if gpu_before and gpu_after:
        print(f'gpu memory: {_format_bytes(gpu_before[0])} -> {_format_bytes(gpu_after[0])} in tensors, '
              f'{_format_bytes(gpu_before[1])} -> {_format_bytes(gpu_after[1])} reserved')
