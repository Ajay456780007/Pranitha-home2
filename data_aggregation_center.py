import numpy as np
from termcolor import cprint


def Get_Acc_PKY_Details(user_id):
    if np.asarray(user_id) >= 11:
        cprint("[❌] Transaction Failed ", color='grey', on_color='on_green')
        gen1 = 0
    else:
        cprint("[✅] Transaction Successful ", color='grey', on_color='on_green')
        gen1 = 1
    if user_id == 1:
        address = '0xBfEB716e7fA76bc9B40dE7db191d04F9D7DC8F98'
        prikey = '0xc656704e21aebc314fbf6b853522ae0a6af41a2fbbdbe145ee7384e6c78d69ab'

    elif user_id == 2:
        address = '0x3848D4D1F16d1539bB49B59279cF3B3b341d0507'
        prikey = '0xf98cb99556204960803afcc17be7c1f08c7c317a919b72ef82586f0005b57a5e'

    elif user_id == 3:
        address = '0x1CD4676C7483b6F4506aB29DC24ed24A3c0fD94E'
        prikey = '0x1e8fd9db1abd8d2cb4d96814e98a375c342b66644aebaf69fe919de23616942f'

    elif user_id == 4:
        address = '0x287594AD2D2EB9F923aCc7680AB0dE4f0249627C'
        prikey = '0x35df298eb3fcac149a810d446e4d7d71b08f37a2143e3f56abb5c44ea20e064e'

    elif user_id == 5:
        address = '0xCd10eb4b3f28976C89b6936689115D2b412feDf1'
        prikey = '0x457d068d78ab9abc9625626acf4c22dd8615f0821c9b813f5cda3aa2ddf7a560'

    elif user_id == 6:
        address = '0xd25fFeC64a94dDAc31bA570165cb74760F97065b'
        prikey = '0x940b30f2e88fcbe577897f97332bbeb3e7f4806e9e0936ce0e0646bd64c5d63d'
    elif user_id == 7:
        address = '0x2944ce94624bcA97F13ac3D42CC86Dade87d01ef'
        prikey = '0x561d9fa865e4310fdee9d02c891f62fcc1e944459c544c3904923b6a1d9e9da5'
    elif user_id == 8:
        address = '0xf2BBfDEd00C620a90058F3F61899008133B6DBdB'
        prikey = '0x1783442fa9dab25ca76357a0c4a552e4f83a347ad260f36971fdcd23c79fd3d2'
    elif user_id == 9:
        address = '0x694fC184D0D043a82378E69C486Ef0DDe2c6fC93'
        prikey = '0x7b989e0b96fc10c61b252840eec1312d8e0b000ab6aa842cbf32220c04a5cf3c'
    else:
        address = '0x697c86F491CC6Ab08ca27e717e163B545f0885e5'
        prikey = '0xca42e79f57b3b95b2c1bb096012f304cdb82bf23c19e44d1de05e97b7dc2dd5a'
    return [address, prikey, gen1]
