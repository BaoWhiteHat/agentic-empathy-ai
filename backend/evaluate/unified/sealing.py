"""Windows user-bound sealing. Normal benchmark loaders never decrypt holdouts."""
import ctypes
from ctypes import wintypes


class Blob(ctypes.Structure):
    _fields_=[('size',wintypes.DWORD),('data',ctypes.POINTER(ctypes.c_byte))]


def _blob(data):
    buffer=ctypes.create_string_buffer(data)
    return Blob(len(data),ctypes.cast(buffer,ctypes.POINTER(ctypes.c_byte))),buffer


def protect(data):
    source,keep=_blob(data);result=Blob()
    if not ctypes.windll.crypt32.CryptProtectData(ctypes.byref(source),'SoulMate sealed evaluation',None,None,None,1,ctypes.byref(result)):
        raise ctypes.WinError()
    try:return ctypes.string_at(result.data,result.size)
    finally:ctypes.windll.kernel32.LocalFree(result.data)


def unprotect(data,*,purpose):
    if purpose not in ('construction_resume','authorized_final_evaluation'):
        raise PermissionError('Holdout access denied')
    source,keep=_blob(data);result=Blob()
    if not ctypes.windll.crypt32.CryptUnprotectData(ctypes.byref(source),None,None,None,None,1,ctypes.byref(result)):
        raise ctypes.WinError()
    try:return ctypes.string_at(result.data,result.size)
    finally:ctypes.windll.kernel32.LocalFree(result.data)
