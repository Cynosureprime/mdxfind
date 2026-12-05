/* Shared hashcat-mode -> mdxfind-type-index map DATA (the entry rows only).
 * Included by BOTH mdxfind.c and hashpipe.c inside their own
 *   struct MapHashcat Maphashcat[] = {  #include "maphashcat_data.h"  };
 * so each program keeps its own symbol/linkage while the TABLE has ONE
 * source of truth (mdxfind.c is authoritative). Split out 2026-12-04 to end
 * the recurring hand-sync drift; hashpipe previously had 5 stale mappings
 * (modes 1000/3500/4521/4522/6000). Last entry is the {65535,65535} terminator;
 * the array-closing brace and ';' stay in each .c file. */
    {0,    1},
    {10,   373},
    {11,   373},  /* 11 | Joomla < 2.5.18  */
    {12,   855},  /* 12 | PostgreSQL */
    {20,   394},
    {21,   394},
    {22,   856},  /* 22 | Juniper NetScreen/SSG (ScreenOS) */
    {23,   857},  /* 23 | Skype */
    {24,   394},  /* 24 | SolarWinds Serv-U */
    {30,   801},  /* md5(utf16le($pass).$salt) */
    {40,   802},  /* md5($salt.utf16le($pass)) */
    {50,   792},  /* HMAC-MD5 (key = $pass) */
    {60,   214},
    {70,   800},  /* md5(utf16le($pass)) */
    {100,  8},
    {101,  457},  /* 101 | nsldap, SHA-1(Base64), Netscape LDAP SHA */
    {110,  405},
    {111,  833},  /* 111 | nsldaps, SSHA-1(Base64), Netscape LDAP SSHA */
    {112,  834},  /* 112 | Oracle S: Type (Oracle 11+) = sha1($pass.hex_decode($salt)) */
    {120,  385},
    {121,  414},
    {122,  853},  /* 122 | macOS v10.4-10.6 SHA1($salt.$pass) */
    {124,  385},  /* 124 | Django (SHA-1) */
    {125,  887},  /* 125 | ArubaOS */
    {130,  803},  /* sha1(utf16le($pass).$salt) */
    {131,  850},  /* 131 | MSSQL (2000) */
    {132,  851},  /* 132 | MSSQL (2005) */
    {133,  858},  /* 133 | JUDYJ(JOB_PEOPLESOFT) */
    {140,  804},  /* sha1($salt.utf16le($pass)) */
    {141,  859},  /* 141 | JUDYJ(JOB_EPISERVER) 6.x < .NET 4 */
    {150,  793},  /* HMAC-SHA1 (key = $pass) */
    {160,  215},
    {170,  727},
    {200,  456},
    {300,  259},
    {400,  455},
    {500,  511},  /* md5crypt */
    {501,  885},  /* 501 | Juniper IVE */
    {600,  841},  /* BLAKE2b-512 */
    {610,  842},  /* BLAKE2b-512($pass.$salt) */
    {620,  843},  /* BLAKE2b-512($salt.$pass) */
    {900,  3},
    {1000, 786},  /* NTLM — hashcat uses simple zero-extend UTF-16LE (NTLMH) */
    {1100, 439},  /* 1100 | Domain Cached Credentials (DCC), MS Cache */
    {1300, 9},
    {1310, 831},  /* 1310 | sha224($pass.$salt) */
    {1320, 832},  /* 1320 | sha224($salt.$pass) */
    {1400, 10},
    {1410, 413},
    {1411, 835},  /* 1411 | SSHA-256(Base64), LDAP {SSHA256} */
    {1420, 412},
    {1421, 860},  /* 1421 | hMailServer */
    {1430, 806},  /* sha256(utf16le($pass).$salt) */
    {1440, 807},  /* sha256($salt.utf16le($pass)) */
    {1441, 859},  /* 1441 | JUDYJ(JOB_EPISERVER) 6.x >= .NET 4 */
    {1450, 795},  /* HMAC-SHA256 (key = $pass) */
    {1460, 217},
    {1470, 805},  /* sha256(utf16le($pass)) */
    {1500, 500},  /* DES */
    {1600, 461},  /* APR1 */
    {1700, 12},   /* SHA-512 */
    {1710, 386},
    {1711, 836},  /* 1711 | SSHA-512(Base64), LDAP {SSHA512} */
    {1720, 388},
    {1722, 854},  /* 1722 | macOS v10.7 SHA512($salt.$pass) */
    {1730, 809},  /* sha512(utf16le($pass).$salt) */
    {1731, 852},  /* 1731 | MSSQL (2012, 2014) */
    {1740, 810},  /* sha512($salt.utf16le($pass)) */
    {1750, 797},  /* HMAC-SHA512 (key = $pass) */
    {1760, 218},
    {1770, 808},  /* sha512(utf16le($pass)) */
    {1800, 513},  /* sha512crypt */
    {2100, 918},   /* 2100 | Domain Cached Credentials 2 (DCC2), MS Cache 2*/
    {2400, 861},  /* 2400 | Cisco-PIX MD5 */
    {2410, 862},  /* 2410 | Cisco-ASA MD5 */
    {2500, 65535}, /* 2500 | WPA/WPA2 */
    {2600, 1},    /* 2600 | md5(md5($pass)) -> MD5 iter 2 */
    {2611, 31},
    {2612, 886},  /* 2612 | PHPS */
    {2630, 373},  /* 2630 | md5(md5($pass.$salt)) */
    {2711, 31},
    {2811, 367},  /* 2811 | MyBB 1.2+ */
    {3000, 379},  /* LM */
    {3100, 896},  /* 3100 | Oracle H: Type (Oracle 7+) */
    {3200, 450},  /* bcrypt */
    {3500, 1},    /* 3500 | md5(md5(md5($pass))) -> MD5 iter 3 */
    {3610, 356},  /* 3610 | md5(md5(md5($pass)).$salt) */
    {3710, 441},
    {3711, 863},  /* 3711 | MediaWiki B type */
    {3730, 864},  /* 3730 | md5($salt1.strtoupper(md5($salt2.$pass))) */
    {3800, 411},
    {3910, 458},
    {4010, 516},
    {4110, 515},
    {4300, 2},
    {4400, 178},
    {4410, 555},  /* 4410 | md5(sha1($pass).$salt) */
    {4420, 443},  /* 4420 | md5(sha1($pass.$salt)) */
    {4430, 817},  /* 4430  | md5(sha1($salt.$pass)) */
    {4500, 8},
    {4510, 310},  /* 4510 | sha1(sha1($pass).$salt) */
    {4520, 520},
    {4521, 520},  /* 4521 | Redmine -> SHA1SALTSHA1PASS */
    {4522, 520},  /* 4522 | PunBB -> SHA1SALTSHA1PASS */
    {4700, 160},
    {4710, 587},  /* 4710 | sha1(md5($pass).$salt) */
    {4711, 308},  /* 4711 | Huawei sha1(md5($pass).$salt) */
    {4800, 888},  /* 4800 | iSCSI CHAP authentication, MD5(CHAP) */
    {4900, 395},
    {5000, 894},  /* 5000 | sha1(sha1($salt.$pass.$salt)) */
    {5100, 1},
    {5200, 919},   /* 5200 | Password Safe v3 */
    {5300, 920},   /* 5300 | IKE-PSK MD5 */
    {5400, 921},   /* 5400 | IKE-PSK SHA1 */
    {5500, 897},  /* 5500 | NetNTLMv1 */
    {5600, 898},  /* 5600 | NetNTLMv2 */
    {5700, 865},  /* 5700 | Cisco-IOS type 4 (SHA256) */
    {5720, 866},  /* 5720 | Cisco-ISE (SHA256, binary salt, 129 iter) */
    {5800, 867},  /* 5800 | Samsung Android Password/PIN  */
    {6000, 17},   /* 6000 | RIPEMD-160 */
    {6050, 798},  /* 6050 | HMAC-RIPEMD160 (key = $pass) */
    {6060, 211},  /* 6060 | HMAC-RIPEMD160 (key = $salt) */
    {6100, 5},
    {6211, 65535}, /* truecrypt */
    {6212, 65535},
    {6213, 65535},
    {6221, 65535},
    {6222, 65535},
    {6223, 65535},
    {6231, 65535},
    {6232, 65535},
    {6233, 65535},
    {6241, 65535},
    {6242, 65535},
    {6243, 65535},
    {6300, 868},  /* 6300 | AIX {smd5}  */
    {6400, 870},  /* 6400 | AIX {ssha256} */
    {6500, 871},  /* 6500 | AIX {ssha512}  */
    {6600, 65535}, /* 6600 | 1Password, agilekeychain */
    {6700, 869},  /* 6700 | AIX {ssha1} */
    {6800, 899},  /* 6800 | LastPass + LastPass sniffed */
    {6900, 13},
    {7000, 900},  /* 7000 | FortiGate (FortiOS) */
    {7100, 533},  /* 7100 | OSX v10.8+ (JUDYJ(JOB_PKCS5S2)-SHA512) */
    {7200, 533},  /* 7200 | GRUB 2 (PBKDF2-SHA512 via $ml$ conversion) */
    {7300, 872},  /* 7300 | IPMI2 RAKP HMAC-SHA1 */
    {7350, 873},  /* 7350 | IPMI2 RAKP HMAC-MD5 */
    {7400, 512},  /* sha256crypt */
    {7401, 875},  /* 7401 | MySQL $A$ (sha256crypt) */
    {7500, 874},  /* 7500 | Kerberos 5 AS-REQ Pre-Auth etype 23 */
    {7700, 922},  /* 7700 | SAP CODVN B (BCODE) */
    {7701, 923},  /* 7701 | SAP CODVN B (BCODE) 4-byte */
    {7800, 924},  /* 7800 | SAP CODVN F/G (PASSCODE) */
    {7801, 925},  /* 7801 | SAP CODVN F/G (PASSCODE) 5-byte */
    {7900, 876},  /* 7900 | JUDYJ(JOB_DRUPAL7) */
    {8000, 877},  /* 8000 | Sybase ASE */
    {8100, 878},  /* 8100 | Citrix NetScaler  */
    {8200, 65535}, /* 8200 | 1Password, cloudkeychain */
    {8300, 879},  /* 8300 | DNSSEC (NSEC3) */
    {8400, 880},  /* 8400 | JUDYJ(JOB_WBB3) */
    {8500, 881},  /* RACF */
    {8501, 926},  /* 8501 | AS/400 DES */
    {8600, 882},  /* 8600 | Lotus Notes/Domino 5  */
    {8700, 883},  /* 8700 | Lotus Notes/Domino 6 */
    {8800, 65535}, /* 8800 | Android FDE <= 4.3 */
    {8900, 884},  /* scrypt */
    {9000, 65535}, /* 9000 | Password Safe v2 */
    {9100, 901},  /* 9100 | Lotus Notes/Domino 8 */
    {9200, 529},  /* 9200 | Cisco-IOS $8$ (JUDYJ(JOB_PKCS5S2)-SHA256) */
    {9300, 917},   /* 9300 | Cisco-IOS $9$ (scrypt) */
    {9400, 65535}, /* 9400 | MS Office 2007  */
    {9500, 65535}, /* 9500 | MS Office 2010 */
    {9600, 65535}, /* 9600 | MS Office 2013  */
    {9700, 65535}, /* MS office */
    {9710, 65535}, /* MS office */
    {9720, 65535}, /* MS office */
    {9800, 65535}, /* MS office */
    {9810, 65535}, /* MS office */
    {9820, 65535}, /* MS office */
    {9900, 264},
    {10000, 530},  /* 10000 | Django (JUDYJ(JOB_PKCS5S2)-SHA256) */
    {10100, 902},  /* SipHash */
    {10200, 903},  /* CRAM-MD5 */
    {10300, 904},   /* 10300 | SAP CODVN H (PWDSALTEDHASH) iSSHA-1 */
    {10400, 65535}, /* 10400 | PDF 1.1 - 1.3 (Acrobat 2 - 4) */
    {10410, 65535}, /* 10410 | PDF 1.1 - 1.3 (Acrobat 2 - 4), collider #1 */
    {10420, 65535}, /* 10420 | PDF 1.1 - 1.3 (Acrobat 2 - 4), collider #2 */
    {10500, 65535}, /* 10500 | PDF 1.4 - 1.6 (Acrobat 5 - 8) */
    {10600, 65535}, /* 10600 | PDF 1.7 Level 3 (Acrobat 9) */
    {10700, 65535}, /* 10700 | PDF 1.7 Level 8 (Acrobat 10 - 11) */
    {10800, 11},
    {10810, 811},  /* 10810 | sha384($pass.$salt) */
    {10820, 812},  /* 10820 | sha384($salt.$pass) */
    {10830, 814},  /* 10830 | sha384(utf16le($pass).$salt) */
    {10840, 815},  /* 10840 | sha384($salt.utf16le($pass)) */
    {10870, 813},  /* 10870 | sha384(utf16le($pass)) */
    {10900, 530},  /* 10900 | JUDYJ(JOB_PKCS5S2)-HMAC-SHA256 */
    {10901, 905},  /* 10901 | RedHat 389-DS LDAP (PBKDF2-HMAC-SHA256) */
    {11000, 394},  /* 11000 | PrestaShop - md5($salt.$pass) */
    {11100, 906},   /* 11100 | PostgreSQL CRAM (MD5) */
    {11200, 907},   /* 11200 | MySQL CRAM (SHA1) */
    {11300, 65535}, /* 11300 | Bitcoin/Litecoin wallet.dat */
    {11400, 65535}, /* 11400 | SIP digest authentication (MD5) */
    {11500, 65535}, /* CRC32 */
    {11600, 1000},  /* 11600 | 7-Zip (7zAES)  */
    {11700, 427},
    {11750, 837},  /* 11750 | HMAC-Streebog-256 (key = $pass) */
    {11760, 838},  /* 11760 | HMAC-Streebog-256 (key = $salt) */
    {11780, 428},
    {11800, 428},  /* 11800 | GOST R 34.11-2012 (Streebog) 512-bit */
    {11850, 839},  /* 11850 | HMAC-Streebog-512 (key = $pass) */
    {11860, 840},  /* 11860 | HMAC-Streebog-512 (key = $salt) */
    {11900, 531},  /* 11900 | JUDYJ(JOB_PKCS5S2)-HMAC-MD5 */
    {12000, 532},  /* 12000 | JUDYJ(JOB_PKCS5S2)-HMAC-SHA1 */
    {12001, 534},  /* 12001 | Atlassian (JUDYJ(JOB_PKCS5S2)-HMAC-SHA1)  */
    {12100, 533},  /* 12100 | JUDYJ(JOB_PKCS5S2)-HMAC-SHA512 */
    {12150, 908},   /* 12150 | Apache Shiro 1 SHA-512 */
    {12200, 909},   /* 12200 | eCryptfs */
    {12300, 910},   /* 12300 | Oracle T: Type (Oracle 12+) */
    {12400, 997},  /* BSDi Extended DES (BSDICRYPT) */
    {12500, 65535}, /* 12500 | RAR3-hp */
    {12600, 911},   /* 12600 | ColdFusion 10+ */
    {12700, 65535}, /* 12700 | Blockchain, My Wallet */
    {12800, 912},   /* 12800 | MS-AzureSync PBKDF2-HMAC-SHA256 */
    {12900, 913},   /* 12900 | Android FDE (Samsung DEK) */
    {13000, 65535}, /* 13000 | RAR5  */
    {13100, 914},   /* 13100 | Kerberos 5 TGS-REP etype 23 */
    {13200, 915},   /* 13200 | AxCrypt */
    {13300, 916},   /* 13300 | AxCrypt in-memory SHA1 */
    {13400, 65535}, /* 13400 | KeePass 1 (AES/Twofish) and KeePass 2 (AES) */
    {13500, 927},  /* 13500 | PeopleSoft PS-TOKEN */
    {13600, 65535}, /* 13600 | WinZip */
    {13711, 65535}, /* Veracrypt */
    {13712, 65535},
    {13713, 65535},
    {13721, 65535},
    {13722, 65535},
    {13723, 65535},
    {13731, 65535},
    {13732, 65535},
    {13733, 65535},
    {13741, 65535},
    {13742, 65535},
    {13743, 65535},
    {13751, 65535},
    {13752, 65535},
    {13753, 65535},
    {13761, 65535},
    {13762, 65535},
    {13763, 65535},
    {13800, 928},  /* 13800 | Windows Phone 8+ PIN/password */
    {13900, 438},  /* 13900 | OpenCart -- e438 sha1(salt.sha1(salt.sha1(pass))) */
    {14000, 848},  /* 14000 | DES (PT = $salt, key = $pass) */
    {14100, 849},  /* 14100 | 3DES (PT = $salt, key = $pass) */
    {14200, 929},  /* 14200 | RACF KDFAES */
    {14400, 521},  /* 14400 | sha1(CX) */
    {14600, 65535}, /* 14600 | LUKS */
    {14700, 65535}, /* 14700 | iTunes backup < 10.0 */
    {14800, 65535}, /* 14800 | iTunes backup >= 10.0 */
    {14900, 65535},
    {15000, 386}, /* 15000 | FileZilla Server >= 0.9.55 -- e386 sha512(pass.salt) */
    {15100, 999},   /* 15100 | Juniper/NetBSD sha1crypt */
    {15200, 65535}, /* 15200 | Blockchain, My Wallet, V2 */
    {15300, 65535}, /* 15300 | DPAPI masterkey file v1 and v2  */
    {15400, 65535}, /* ChaCha20 */
    {15500, 65535}, /* 15500 | JKS Java Key Store Private Keys (SHA1) */
    {15600, 65535}, /* 15600 | Ethereum Wallet, JUDYJ(JOB_PKCS5S2)-HMAC-SHA256 */
    {15700, 65535}, /* 15700 | Ethereum Wallet, SCRYPT */
    {16100, 930},  /* 16100 | TACACS+ */
    {16200, 931},  /* 16200 | Apple Secure Notes */
    {16400, 932},  /* 16400 | CRAM-MD5 Dovecot */
    {16500, 933},  /* 16500 | JWT (JSON Web Token) */
    {16700, 931},  /* 16700 | FileVault 2 (same as 16200 Apple Secure Notes) */
    {16800, 942},  /* 16800 | WPA-PMKID-PBKDF2 */
    {16900, 944},  /* 16900 | Ansible Vault */
    {17300, 88},   /* 17300 | SHA3-224 */
    {17400, 89},   /* 17400 | SHA3-256 */
    {17500, 90},   /* 17500 | SHA3-384 */
    {17600, 91},   /* 17600 | SHA3-512 */
    {17700, 84},   /* 17700 | Keccak-224 */
    {17800, 85},   /* 17800 | Keccak-256 */
    {17900, 86},   /* 17900 | Keccak-384 */
    {18000, 87},   /* 18000 | Keccak-512 */
    {18300, 945},  /* 18300 | Apple File System (APFS) */
    {18500, 287},  /* 18500 | sha1(md5(md5($pass))) */
    {19000, 934},  /* 19000 | QNX /etc/shadow (MD5) */
    {19100, 935},  /* 19100 | QNX /etc/shadow (SHA256) */
    {19200, 936},  /* 19200 | QNX /etc/shadow (SHA512) */
    {19210, 937},  /* 19210 | QNX 7 /etc/shadow (SHA512) */
    {19300, 938},  /* 19300 | sha1($salt1.$pass.$salt2) */
    {19500, 939},  /* 19500 | Ruby on Rails Restful-Authentication */
    {19800, 940},  /* 19800 | Kerberos 5, etype 17, Pre-Auth */
    {19900, 941},  /* 19900 | Kerberos 5, etype 18, Pre-Auth */
    {20200, 533},  /* 20200 | Python passlib pbkdf2-sha512 */
    {20300, 530},  /* 20300 | Python passlib pbkdf2-sha256 */
    {20400, 532},  /* 20400 | Python passlib pbkdf2-sha1 */
    {20600, 946},  /* 20600 | Oracle Transportation Management (SHA256) */
    {20710, 382},  /* 20710 | sha256(sha256($pass).$salt) */
    {20711, 891},  /* 20711 | AuthMe sha256 ($SHA$salt$hash) */
    {20712, 892},  /* 20712 | RSA NetWitness (UCHASH:BASE64SALT) */
    {20720, 523},  /* 20720 | sha256($salt.sha256($pass)) */
    {20730, 413},  /* 20730 | sha256(sha256($pass.$salt)) */
    {20800, 164},  /* 20800 | sha256(md5($pass)) */
    {20900, 442},  /* 20900 | md5(sha1($pass).md5($pass).sha1($pass)) */
    {21000, 38},   /* 21000 | BitShares sha512(sha512_bin($pass)) */
    {21100, 469},  /* 21100 | sha1(md5($pass.$salt)) */
    {21200, 440},  /* 21200 | md5(sha1($salt).md5($pass)) */
    {21300, 528},  /* 21300 | md5($salt.sha1($salt.$pass)) */
    {21310, 822},  /* 21310 | md5($salt.sha1($pepper.$pass)) */
    {21400, 36},   /* 21400 | sha256(sha256_bin($pass)) */
    {21420, 826},  /* 21420 | sha256($salt.sha256_raw($pass)) */
    {21500, 949},  /* 21500 | SolarWinds Orion */
    {21501, 950},  /* 21501 | SolarWinds Orion v2 */
    {21600, 948},  /* 21600 | Web2py pbkdf2-sha512 */
    {21900, 821},  /* 21900 | md5(md5($pass.$salt).$pepper) */
    {22000, 942},  /* 22000 | WPA-PBKDF2-PMKID+EAPOL */
    {22001, 990},  /* 22001 | WPA-PMK-PMKID+EAPOL (raw PMK) */
    {22200, 893},  /* 22200 | Citrix NetScaler SHA512 */
    {22300, 825},  /* 22300 | sha256($salt.$pass.$salt) */
    {22301, 947},  /* 22301 | Telegram Mobile App Passcode (SHA256) */
    {22800, 951},  /* 22800 | Simpla CMS md5($salt.$pass.md5($pass)) */
    {23100, 952},  /* 23100 | Apple Keychain */
    {23300, 953},  /* 23300 | Apple iWork */
    {23400, 954},  /* 23400 | Bitwarden */
    {24100, 955},  /* 24100 | MongoDB ServerKey SCRAM-SHA-1 */
    {24200, 956},  /* 24200 | MongoDB ServerKey SCRAM-SHA-256 */
    {24300, 823},  /* 24300 | sha1($salt.sha1($pass.$salt)) */
    {24600, 961},  /* 24600 | SQLCipher */
    {24800, 958},  /* 24800 | Umbraco HMAC-SHA1 */
    {24900, 959},  /* 24900 | Dahua Authentication MD5 */
    {24901, 960},  /* 24901 | Besder Authentication MD5 */
    {25600, 451},  /* 25600 | bcrypt(md5($pass)) */
    {25800, 452},  /* 25800 | bcrypt(sha1($pass)) */
    {26200, 536},  /* 26200 | OpenEdge Progress Encode (hashcat 8.1.0) */
    {26300, 957},  /* 26300 | FortiGate256 (FortiOS256) */
    {26401, 963},  /* 26401 | AES-128-ECB NOKDF */
    {26402, 964},  /* 26402 | AES-192-ECB NOKDF */
    {26403, 965},  /* 26403 | AES-256-ECB NOKDF */
    {27200, 962},  /* 27200 | Ruby on Rails Restful Auth */
    {27400, 966},  /* 27400 | VMware VMX */
    {27800, 972},  /* 27800 | MurmurHash3 */
    {28300, 1068}, /* 28300 | Teamspeak 3: sha1(base64(sha1($pass)).$salt) (hashcat 8.1.0) */
    {28400, 967},  /* 28400 | bcrypt(sha512($pass)) */
    {28600, 968},  /* 28600 | PostgreSQL SCRAM-SHA-256 */
    {28700, 969},  /* 28700 | Amazon AWS Signature Version 4 */
    {28800, 970},  /* 28800 | Kerberos 5, etype 17, DB */
    {28900, 971},  /* 28900 | Kerberos 5, etype 18, DB */
    {29000, 824},  /* 29000 | sha1($salt.sha1(utf16le($user):utf16le($pass))) */
    {30000, 889},  /* 30000 | Python Werkzeug MD5 (HMAC-MD5 key=$salt) */
    {30120, 890},  /* 30120 | Python Werkzeug SHA256 (HMAC-SHA256 key=$salt) */
    {30420, 36},   /* 30420 | DANE RFC7929/RFC8162 SHA2-256 (truncated SHA256RAW) */
    {30500, 820},  /* 30500 | md5(md5($salt).md5(md5($pass))) */
    {30600, 577},  /* 30600 | bcrypt(sha256($pass)) */
    {30601, 989},  /* 30601 | bcrypt(HMAC-SHA256($pass)) */
    {30700, 65535}, /* Anope IRC Services — not PBKDF2 */
    {31000, 844},  /* 31000 | BLAKE2s-256 */
    {31100, 988},  /* 31100 | ShangMi 3 (SM3) */
    {31200, 973},  /* 31200 | Veeam VBK */
    {31300, 974},  /* 31300 | MS SNTP */
    {31700, 819},  /* 31700 | md5(md5(md5($pass).$salt).$pepper) */
    {32000, 975},  /* 32000 | NetIQ SSPR (MD5) */
    {32010, 976},  /* 32010 | NetIQ SSPR (SHA1) */
    {32020, 977},  /* 32020 | NetIQ SSPR (SHA-1 with Salt) */
    {32030, 978},  /* 32030 | NetIQ SSPR (SHA-256 with Salt) */
    {32031, 978},  /* 32031 | Adobe AEM (SSPR, SHA-256 with Salt) */
    {32040, 979},  /* 32040 | NetIQ SSPR (SHA-512 with Salt) */
    {32041, 979},  /* 32041 | Adobe AEM (SSPR, SHA-512 with Salt) */
    {32050, 532},  /* 32050 | NetIQ SSPR (PBKDF2WithHmacSHA1) → PBKDF2_SHA1 */
    {32300, 980},  /* 32300 | Empire CMS (Admin password) */
    {32410, 387},  /* 32410 | sha512(sha512($pass).$salt) */
    {32420, 510},  /* 32420 | sha512(sha512_bin($pass).$salt) */
    {32600, 827},  /* 32600 | whirlpool($salt.$pass.$salt) */
    {32800, 188},  /* 32800 | md5(sha1(md5($pass))) */
    {32900, 981},  /* 32900 | PBKDF1-SHA1 */
    {33000, 991},  /* 33000 | md5($salt1.$pass.$salt2) */
    {33100, 818},  /* 33100 | md5($salt.md5($pass).$salt) — note: different from 515 which is md5($salt.md5($pass.$salt)) */
    {33300, 828},  /* 33300 | HMAC-BLAKE2S */
    {33600, 816},  /* 33600 | ripemd320($pass) */
    {33650, 799},  /* 33650 | HMAC-RIPEMD320 (key = $pass) */
    {33660, 213},  /* 33660 | HMAC-RIPEMD320 (key = $salt) */
    {33700, 982},  /* 33700 | Microsoft Online Account (PBKDF2-HMAC-SHA256 + AES256) */
    {33800, 983},  /* 33800 | WBB4 bcrypt(bcrypt($pass)) */
    {33900, 895},  /* 33900 | Citrix NetScaler (PBKDF2-HMAC-SHA256) */
    {34000, 987},  /* 34000 | Argon2 */
    {34200, 829},  /* 34200 | MurmurHash64A */
    {34201, 830},  /* 34201 | MurmurHash64A (seed=0) */
    {34400, 9},    /* 34400 | sha224(sha224($pass)) */
    {34500, 766},  /* 34500 | sha224(sha1($pass)) */
    {34600, 29},   /* 34600 | MD6-256 */
    {34800, 845},  /* 34800 | BLAKE2b-256 */
    {34810, 846},  /* 34810 | BLAKE2b-256($pass.$salt) */
    {34820, 847},  /* 34820 | BLAKE2b-256($salt.$pass) */
    {35000, 984},  /* 35000 | SAP CODVN H (PWDSALTEDHASH) isSHA512 */
    {35100, 985},  /* 35100 | sm3crypt $sm3$ */
    {35200, 986},  /* 35200 | AS/400 SSHA1 */
    {35500, 993},  /* 35500 | WordPress bcrypt(hmac-sha384($pass)) */
    {35600, 994},  /* 35600 | gost12512crypt */
    {35800, 992},  /* 35800 | Symfony Legacy SHA256 */
    {36600, 1066}, /* 36600 | PBKDF2-HMAC-SHA512(utf16le($pass)) (hashcat 8.1.0) */
    {36601, 1067}, /* 36601 | MSSQL (2025): PBKDF2-SHA512(utf16le($pass),salt,100000) (hashcat 8.1.0) */
    {37400, 1069}, /* 37400 | RACF DES Passphrase: chained DES-EBCDIC (hashcat 8.1.0) */
    {37500, 1070}, /* 37500 | RACF KDFAES Passphrase: sha256-key memory-hard PBKDF2+AES (hashcat 8.1.0) */
    {40009, 831},  /* 40009 | sha224($pass.$salt) (hashcat 8.1.0) */
    {40010, 832},  /* 40010 | sha224($salt.$pass) (hashcat 8.1.0) */
    {40011, 919},  /* 40011 | Password Safe v3 (hashcat 8.1.0) */
    {40012, 866},  /* 40012 | Cisco-ISE Hashed Password (SHA256) (hashcat 8.1.0) */
    {40013, 798},  /* 40013 | HMAC-RIPEMD160 (key = $pass) (hashcat 8.1.0) */
    {40014, 211},  /* 40014 | HMAC-RIPEMD160 (key = $salt) (hashcat 8.1.0) */
    {40019, 533},  /* 40019 | GRUB 2 (hashcat 8.1.0) */
    {40023, 904},  /* 40023 | SAP CODVN H (PWDSALTEDHASH) iSSHA-1 (hashcat 8.1.0) */
    {40024, 530},  /* 40024 | PBKDF2-HMAC-SHA256 (hashcat 8.1.0) */
    {40025, 905},  /* 40025 | RedHat 389-DS LDAP (PBKDF2-HMAC-SHA256) (hashcat 8.1.0) */
    {40026, 394},  /* 40026 | PrestaShop - md5($salt.$pass) */
    {40027, 837},  /* 40027 | HMAC-Streebog-256 (key = $pass), big-endian (hashcat 8.1.0) */
    {40028, 838},  /* 40028 | HMAC-Streebog-256 (key = $salt), big-endian (hashcat 8.1.0) */
    {40029, 839},  /* 40029 | HMAC-Streebog-512 (key = $pass), big-endian (hashcat 8.1.0) */
    {40030, 840},  /* 40030 | HMAC-Streebog-512 (key = $salt), big-endian (hashcat 8.1.0) */
    {40031, 531},  /* 40031 | PBKDF2-HMAC-MD5 (hashcat 8.1.0) */
    {40032, 532},  /* 40032 | PBKDF2-HMAC-SHA1 (hashcat 8.1.0) */
    {40033, 534},  /* 40033 | Atlassian (PBKDF2-HMAC-SHA1) (hashcat 8.1.0) */
    {40034, 533},  /* 40034 | PBKDF2-HMAC-SHA512 (hashcat 8.1.0) */
    {40036, 910},  /* 40036 | Oracle T: Type (Oracle 12+) (hashcat 8.1.0) */
    {40037, 912},  /* 40037 | MS-AzureSync PBKDF2-HMAC-SHA256 (hashcat 8.1.0) */
    {40039, 287},  /* 40039 | sha1(md5(md5($pass))) (hashcat 8.1.0) */
    {40041, 937},  /* 40041 | QNX 7 /etc/shadow (SHA512) (hashcat 8.1.0) */
    {40045, 946},  /* 40045 | Oracle Transportation Management (SHA256) (hashcat 8.1.0) */
    {40046, 523},  /* 40046 | sha256($salt.sha256($pass)) (hashcat 8.1.0) */
    {40047, 413},  /* 40047 | sha256(sha256($pass.$salt)) -> SHA256PASSSALT iter 2 (hashcat 8.1.0) */
    {40048, 528},  /* 40048 | md5($salt.sha1($salt.$pass)) (hashcat 8.1.0) */
    {40049, 826},  /* 40049 | sha256($salt.sha256_bin($pass)) (hashcat 8.1.0) */
    {40051, 951},  /* 40051 | Simpla CMS - md5($salt.$pass.md5($pass)) (hashcat 8.1.0) */
    {40054, 957},  /* 40054 | FortiGate256 (FortiOS256) (hashcat 8.1.0) */
    {40067, 387},  /* 40067 | sha512(sha512($pass).$salt) (hashcat 8.1.0) */
    {40068, 510},  /* 40068 | sha512(sha512_bin($pass).$salt) (hashcat 8.1.0) */
    {40069, 827},  /* 40069 | CubeCart (whirlpool($salt.$pass.$salt)) (hashcat 8.1.0) */
    {40070, 981},  /* 40070 | PBKDF1-SHA1 (hashcat 8.1.0) */
    {40071, 818},  /* 40071 | md5($salt.md5($pass).$salt) (hashcat 8.1.0) */
    {40072, 828},  /* 40072 | HMAC-BLAKE2S (key = $pass) (hashcat 8.1.0) */
    {40073, 799},  /* 40073 | HMAC-RIPEMD320 (key = $pass) (hashcat 8.1.0) */
    {40074, 213},  /* 40074 | HMAC-RIPEMD320 (key = $salt) (hashcat 8.1.0) */
    {40075, 895},  /* 40075 | Citrix NetScaler (PBKDF2-HMAC-SHA256) (hashcat 8.1.0) */
    {40076, 9},    /* 40076 | sha224(sha224($pass)) -> SHA224 iter 2 (hashcat 8.1.0; same as mode 34400) */
    {40077, 766},  /* 40077 | sha224(sha1($pass)) (hashcat 8.1.0) */
    {40078, 984},  /* 40078 | SAP CODVN H (PWDSALTEDHASH) isSHA512 (hashcat 8.1.0) */
    {40081, 1016},  /* 40081 | SAP CODVN H (PWDSALTEDHASH) iSSHA-256 (hashcat 8.1.0) */
    {40082, 1017},  /* 40082 | SAP CODVN H (PWDSALTEDHASH) iSSHA-384 (hashcat 8.1.0) */
    {40084, 4},  /* 40084 | MD2 (hashcat 8.1.0) */
    {40085, 7},  /* 40085 | SHA-0 (hashcat 8.1.0) */
    {40086, 16},  /* 40086 | RIPEMD-128 (hashcat 8.1.0) */
    {40087, 1002},  /* 40087 | RIPEMD-256 (hashcat 8.1.0) */
    {40088, 14},  /* 40088 | GOST R 34.11-94 (CryptoPro) (hashcat 8.1.0) */
    {40089, 18},  /* 40089 | Tiger (hashcat 8.1.0) */
    {40090, 18},  /* 40090 | Tiger-128 (hashcat 8.1.0) */
    {40091, 18},  /* 40091 | Tiger-160 (hashcat 8.1.0) */
    {40092, 115},  /* 40092 | Tiger2 (hashcat 8.1.0) */
    {40093, 19},  /* 40093 | TTH (Tiger Tree Hash, single leaf) (hashcat 8.1.0) */
    {40094, 25},  /* 40094 | Snefru-128 (hashcat 8.1.0) */
    {40095, 26},  /* 40095 | Snefru-256 (hashcat 8.1.0) */
    {40096, 111},  /* 40096 | Skein-512-224 (hashcat 8.1.0) */
    {40097, 112},  /* 40097 | Skein-512-256 (hashcat 8.1.0) */
    {40098, 113},  /* 40098 | Skein-512-384 (hashcat 8.1.0) */
    {40099, 114},  /* 40099 | Skein-512-512 (hashcat 8.1.0) */
    {40100, 96},  /* 40100 | PANAMA (hashcat 8.1.0) */
    {40101, 32},  /* 40101 | MDC-2 (hashcat 8.1.0) */
    {40102, 6},  /* 40102 | HAVAL-128 (3 passes) (hashcat 8.1.0) */
    {40103, 39},  /* 40103 | HAVAL-128 (4 passes) (hashcat 8.1.0) */
    {40104, 40},  /* 40104 | HAVAL-128 (5 passes) (hashcat 8.1.0) */
    {40105, 41},  /* 40105 | HAVAL-160 (3 passes) (hashcat 8.1.0) */
    {40106, 42},  /* 40106 | HAVAL-160 (4 passes) (hashcat 8.1.0) */
    {40107, 43},  /* 40107 | HAVAL-160 (5 passes) (hashcat 8.1.0) */
    {40108, 44},  /* 40108 | HAVAL-192 (3 passes) (hashcat 8.1.0) */
    {40109, 45},  /* 40109 | HAVAL-192 (4 passes) (hashcat 8.1.0) */
    {40110, 46},  /* 40110 | HAVAL-192 (5 passes) (hashcat 8.1.0) */
    {40111, 47},  /* 40111 | HAVAL-224 (3 passes) (hashcat 8.1.0) */
    {40112, 48},  /* 40112 | HAVAL-224 (4 passes) (hashcat 8.1.0) */
    {40113, 49},  /* 40113 | HAVAL-224 (5 passes) (hashcat 8.1.0) */
    {40114, 15},  /* 40114 | HAVAL-256 (3 passes) (hashcat 8.1.0) */
    {40115, 50},  /* 40115 | HAVAL-256 (4 passes) (hashcat 8.1.0) */
    {40116, 51},  /* 40116 | HAVAL-256 (5 passes) (hashcat 8.1.0) */
    {40117, 52},  /* 40117 | BLAKE-224 (hashcat 8.1.0) */
    {40118, 53},  /* 40118 | BLAKE-256 (hashcat 8.1.0) */
    {40119, 54},  /* 40119 | BLAKE-384 (hashcat 8.1.0) */
    {40120, 55},  /* 40120 | BLAKE-512 (hashcat 8.1.0) */
    {40121, 56},  /* 40121 | BMW-224 (hashcat 8.1.0) */
    {40122, 57},  /* 40122 | BMW-256 (hashcat 8.1.0) */
    {40123, 58},  /* 40123 | BMW-384 (hashcat 8.1.0) */
    {40124, 59},  /* 40124 | BMW-512 (hashcat 8.1.0) */
    {40125, 60},  /* 40125 | CubeHash-224 (hashcat 8.1.0) */
    {40126, 61},  /* 40126 | CubeHash-256 (hashcat 8.1.0) */
    {40127, 62},  /* 40127 | CubeHash-384 (hashcat 8.1.0) */
    {40128, 63},  /* 40128 | CubeHash-512 (hashcat 8.1.0) */
    {40129, 64},  /* 40129 | ECHO-224 (hashcat 8.1.0) */
    {40130, 65},  /* 40130 | ECHO-256 (hashcat 8.1.0) */
    {40131, 66},  /* 40131 | ECHO-384 (hashcat 8.1.0) */
    {40132, 67},  /* 40132 | ECHO-512 (hashcat 8.1.0) */
    {40133, 68},  /* 40133 | Fugue-224 (hashcat 8.1.0) */
    {40134, 69},  /* 40134 | Fugue-256 (hashcat 8.1.0) */
    {40135, 70},  /* 40135 | Fugue-384 (hashcat 8.1.0) */
    {40136, 71},  /* 40136 | Fugue-512 (hashcat 8.1.0) */
    {40137, 72},  /* 40137 | Groestl-224 (hashcat 8.1.0) */
    {40138, 73},  /* 40138 | Groestl-256 (hashcat 8.1.0) */
    {40139, 74},  /* 40139 | Groestl-384 (hashcat 8.1.0) */
    {40140, 75},  /* 40140 | Groestl-512 (hashcat 8.1.0) */
    {40141, 76},  /* 40141 | Hamsi-224 (hashcat 8.1.0) */
    {40142, 77},  /* 40142 | Hamsi-256 (hashcat 8.1.0) */
    {40143, 78},  /* 40143 | Hamsi-384 (hashcat 8.1.0) */
    {40144, 79},  /* 40144 | Hamsi-512 (hashcat 8.1.0) */
    {40145, 80},  /* 40145 | JH-224 (hashcat 8.1.0) */
    {40146, 81},  /* 40146 | JH-256 (hashcat 8.1.0) */
    {40147, 82},  /* 40147 | JH-384 (hashcat 8.1.0) */
    {40148, 83},  /* 40148 | JH-512 (hashcat 8.1.0) */
    {40149, 92},  /* 40149 | Luffa-224 (hashcat 8.1.0) */
    {40150, 93},  /* 40150 | Luffa-256 (hashcat 8.1.0) */
    {40151, 94},  /* 40151 | Luffa-384 (hashcat 8.1.0) */
    {40152, 95},  /* 40152 | Luffa-512 (hashcat 8.1.0) */
    {40153, 99},  /* 40153 | Shabal-224 (hashcat 8.1.0) */
    {40154, 100},  /* 40154 | Shabal-256 (hashcat 8.1.0) */
    {40155, 101},  /* 40155 | Shabal-384 (hashcat 8.1.0) */
    {40156, 102},  /* 40156 | Shabal-512 (hashcat 8.1.0) */
    {40157, 103},  /* 40157 | SHAvite-3-224 (hashcat 8.1.0) */
    {40158, 104},  /* 40158 | SHAvite-3-256 (hashcat 8.1.0) */
    {40159, 105},  /* 40159 | SHAvite-3-384 (hashcat 8.1.0) */
    {40160, 106},  /* 40160 | SHAvite-3-512 (hashcat 8.1.0) */
    {40161, 107},  /* 40161 | SIMD-224 (hashcat 8.1.0) */
    {40162, 108},  /* 40162 | SIMD-256 (hashcat 8.1.0) */
    {40163, 109},  /* 40163 | SIMD-384 (hashcat 8.1.0) */
    {40164, 110},  /* 40164 | SIMD-512 (hashcat 8.1.0) */
    {40165, 22},  /* 40165 | HAS-160 (hashcat 8.1.0) */
    {40166, 23},  /* 40166 | EDON-R-256 (hashcat 8.1.0) */
    {40167, 24},  /* 40167 | EDON-R-512 (hashcat 8.1.0) */
    {40168, 27},  /* 40168 | MD6-128 (hashcat 8.1.0) */
    {40170, 30},  /* 40170 | MD6-512 (hashcat 8.1.0) */
    {40171, 97},  /* 40171 | RadioGatun[32] (first 128 bits) (hashcat 8.1.0) */
    {40172, 98},  /* 40172 | RadioGatun[64] (hashcat 8.1.0) */
    {40173, 118},  /* 40173 | RIPEMD (original) (hashcat 8.1.0) */
    {40174, 116},  /* 40174 | Whirlpool-0 (hashcat 8.1.0) */
    {40175, 117},  /* 40175 | Whirlpool-T (hashcat 8.1.0) */
    {46100, 998},  /* 46100 | gost-yescrypt (team-local mode; not upstream hashcat) */
    {67000, 995},  /* 67000 | yescrypt */
    {70100, 884},  /* 70100 | scrypt [Bridged: Scrypt-Jane SMix] (hashcat 8.1.0) */
    {70200, 884},  /* 70200 | scrypt [Bridged: Scrypt-Yescrypt] (hashcat 8.1.0) */
    {65535, 65535}  /* terminator: loops run while .hc != 65535 */
