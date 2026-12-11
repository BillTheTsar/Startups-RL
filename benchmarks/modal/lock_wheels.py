"""Resolve the two pilot pins from public Linux wheel metadata without installing packages."""
import email
from functools import cache
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import urlopen

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version, InvalidVersion

TARGET = dict(python_version="3.13", python_full_version="3.13.18", sys_platform="linux",
              os_name="posix", platform_machine="x86_64", platform_system="Linux",
              implementation_name="cpython", implementation_version="3.13.18", extra="")


@cache
def read(url):
    with urlopen(url, timeout=30) as r:
        return r.read()


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.urls.append(dict(attrs)["href"])


def compatible(filename):
    if not filename.endswith(".whl"):
        return False
    tags=parse_wheel_filename(filename)[3]
    for tag in tags:
        plat=tag.platform
        if plat != "any" and not (plat.startswith(("linux_","manylinux")) and plat.endswith("_x86_64")):
            continue
        if tag.interpreter in ("py3","py313","cp313") and tag.abi in ("none","cp313","abi3"):
            return True
        if re.fullmatch(r"cp3\d+",tag.interpreter) and int(tag.interpreter[3:])<=13 and tag.abi=="abi3":
            return True
    return False


def main():
    index="https://download.pytorch.org/whl/cu130/torch/"
    links=Links()
    links.feed(read(index).decode())
    url, = [urljoin(index,u) for u in links.urls if
            "torch-2.14.1+cu130-cp313-cp313-manylinux_2_28_x86_64.whl" in unquote(u)]
    url, digest=url.split("#sha256=")
    torch_deps=email.message_from_bytes(read(url+".metadata")).get_all("Requires-Dist",[])
    chosen={"torch":("2.14.1+cu130",url,digest)}
    pending=[Requirement(r) for r in ["numpy==2.5.4",*torch_deps]]
    extras_seen=set()
    while pending:
        req=pending.pop(0)
        if req.marker and not req.marker.evaluate(TARGET):
            continue
        name=canonicalize_name(req.name)
        if name in chosen:
            version=chosen[name][0]
            if version not in req.specifier:
                raise ValueError(f"dependency conflict: {req} vs {version}")
        else:
            info=json.loads(read(f"https://pypi.org/pypi/{name}/json"))
            releases=[]
            for raw in info["releases"]:
                try:
                    version_key=Version(raw)
                except InvalidVersion:
                    continue
                if version_key in req.specifier and not version_key.is_prerelease:
                    releases.append((version_key,raw))
            for v,raw in sorted(releases,reverse=True):
                wheels=[w for w in info["releases"][raw] if not w["yanked"] and compatible(w["filename"])
                        and "3.13.18" in SpecifierSet(w.get("requires_python") or "")]
                if wheels:
                    w=wheels[0]
                    version=str(v)
                    chosen[name]=(version,w["url"],w["digests"]["sha256"])
                    break
            else:
                raise ValueError(f"no Linux cp313 wheel for {req}")
        if name=="torch":
            continue
        for extra in {""} | req.extras:
            if (name,extra) in extras_seen:
                continue
            extras_seen.add((name,extra))
            selected_url=chosen[name][1]
            metadata=email.message_from_bytes(read(selected_url+".metadata"))
            for dep in map(Requirement,metadata.get_all("Requires-Dist",[])):
                if not dep.marker or dep.marker.evaluate(TARGET | {"extra":extra}):
                    dep.marker=None
                    pending.append(dep)
    lines=[]
    for name,(version,url,digest) in sorted(chosen.items()):
        if urlsplit(url).hostname not in ("download.pytorch.org","download-r2.pytorch.org","files.pythonhosted.org") or not re.fullmatch("[0-9a-f]{64}",digest):
            raise ValueError(f"unexpected wheel origin for {name}")
        lines.append(f"{name} @ {url} --hash=sha256:{digest}")
    Path(__file__).with_name("linux-wheels.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Locked {len(lines)} Linux wheels.")


if __name__=="__main__":
    main()
