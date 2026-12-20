"""The self-signed certificate for https on the local network.

A small certificate authority of vidcomp's own (data/tls/vidcomp-ca.crt) signs
the server's certificate. Phones and other PCs show a warning the first time;
installing the CA certificate on a device (download it from /ca.crt) removes
the warning for good, even after the server certificate is renewed for a new
network address. The private keys never leave data/tls.
"""
from __future__ import annotations

import datetime
import ipaddress
import os
import socket

from . import paths
from .log import log

DIR = os.path.join(paths.DATA, "tls")
CA_CRT = os.path.join(DIR, "vidcomp-ca.crt")
CA_KEY = os.path.join(DIR, "vidcomp-ca.key")
CRT = os.path.join(DIR, "server.crt")
KEY = os.path.join(DIR, "server.key")


def _names(lan_ip: str) -> tuple[list[str], list[str]]:
    dns = ["localhost"]
    host = socket.gethostname()
    if host:
        dns += [host, host.lower() + ".local"]
    ips = ["127.0.0.1", "::1"]
    if lan_ip:
        ips.append(lan_ip)
    return sorted(set(dns)), ips


def _write(path: str, data: bytes):
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def _key():
    from cryptography.hazmat.primitives.asymmetric import rsa
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _pem_key(k) -> bytes:
    from cryptography.hazmat.primitives import serialization
    return k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                           serialization.NoEncryption())


def _ca():
    """The CA's (certificate, key), made on first use; valid for 10 years."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.x509.oid import NameOID
    if os.path.isfile(CA_CRT) and os.path.isfile(CA_KEY):
        with open(CA_CRT, "rb") as f:
            crt = x509.load_pem_x509_certificate(f.read())
        with open(CA_KEY, "rb") as f:
            key = serialization.load_pem_private_key(f.read(), None)
        if crt.not_valid_after_utc > datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=60):
            return crt, key
    key = _key()
    now = datetime.datetime.now(datetime.timezone.utc)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"vidcomp local CA ({socket.gethostname()})"),
                      x509.NameAttribute(NameOID.ORGANIZATION_NAME, "vidcomp")])
    crt = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
           .serial_number(x509.random_serial_number())
           .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=3650))
           .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
           .add_extension(x509.KeyUsage(digital_signature=False, content_commitment=False, key_encipherment=False,
                                        data_encipherment=False, key_agreement=False, key_cert_sign=True,
                                        crl_sign=True, encipher_only=False, decipher_only=False), critical=True)
           .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
           .sign(key, hashes.SHA256()))
    _write(CA_KEY, _pem_key(key))
    _write(CA_CRT, crt.public_bytes(serialization.Encoding.PEM))
    for p in (CRT, KEY):         # signed by the old CA
        if os.path.isfile(p):
            os.remove(p)
    log.info("made a new certificate authority for https (data/tls/vidcomp-ca.crt)")
    return crt, key


def _fresh(dns: list[str], ips: list[str], ca) -> bool:
    """The server certificate exists, is signed by this CA, covers these names and is not about to expire."""
    from cryptography import x509
    if not (os.path.isfile(CRT) and os.path.isfile(KEY)):
        return False
    try:
        with open(CRT, "rb") as f:
            crt = x509.load_pem_x509_certificate(f.read())
        if crt.issuer != ca.subject:
            return False
        if crt.not_valid_after_utc < datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=30):
            return False
        san = crt.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        have_dns = set(san.get_values_for_type(x509.DNSName))
        have_ip = {str(i) for i in san.get_values_for_type(x509.IPAddress)}
        return set(dns) <= have_dns and {str(ipaddress.ip_address(i)) for i in ips} <= have_ip
    except Exception:
        return False


def ensure(lan_ip: str = "") -> tuple[str, str]:
    """(certificate, key) paths for the server, made or renewed as needed
    (a new network address gets a new certificate from the same CA)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    os.makedirs(DIR, exist_ok=True)
    ca_crt, ca_key = _ca()
    dns, ips = _names(lan_ip)
    if _fresh(dns, ips, ca_crt):
        return CRT, KEY
    key = _key()
    now = datetime.datetime.now(datetime.timezone.utc)
    crt = (x509.CertificateBuilder()
           .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, lan_ip or "localhost")]))
           .issuer_name(ca_crt.subject).public_key(key.public_key())
           .serial_number(x509.random_serial_number())
           # at most 825 days: Apple devices refuse longer-lived server certificates
           .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=800))
           .add_extension(x509.SubjectAlternativeName([x509.DNSName(d) for d in dns]
                                                      + [x509.IPAddress(ipaddress.ip_address(i)) for i in ips]),
                          critical=False)
           .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
           .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=True,
                                        data_encipherment=False, key_agreement=False, key_cert_sign=False,
                                        crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
           .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
           .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
           .sign(ca_key, hashes.SHA256()))
    _write(KEY, _pem_key(key))
    _write(CRT, crt.public_bytes(serialization.Encoding.PEM) + ca_crt.public_bytes(serialization.Encoding.PEM))
    log.info(f"made the https certificate for {', '.join(dns + ips)}")
    return CRT, KEY
