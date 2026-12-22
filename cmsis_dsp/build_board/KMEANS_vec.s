
build_board/KMEANS.elf:     file format elf32-littlearm


Disassembly of section .text:

34180750 <__do_global_dtors_aux>:
34180750:	b510      	push	{r4, lr}
34180752:	4c05      	ldr	r4, [pc, #20]	@ (34180768 <__do_global_dtors_aux+0x18>)
34180754:	7823      	ldrb	r3, [r4, #0]
34180756:	b933      	cbnz	r3, 34180766 <__do_global_dtors_aux+0x16>
34180758:	4b04      	ldr	r3, [pc, #16]	@ (3418076c <__do_global_dtors_aux+0x1c>)
3418075a:	b113      	cbz	r3, 34180762 <__do_global_dtors_aux+0x12>
3418075c:	4804      	ldr	r0, [pc, #16]	@ (34180770 <__do_global_dtors_aux+0x20>)
3418075e:	f3af 8000 	nop.w
34180762:	2301      	movs	r3, #1
34180764:	7023      	strb	r3, [r4, #0]
34180766:	bd10      	pop	{r4, pc}
34180768:	341c79d8 	.word	0x341c79d8
3418076c:	00000000 	.word	0x00000000
34180770:	3418bab8 	.word	0x3418bab8

34180774 <frame_dummy>:
34180774:	b508      	push	{r3, lr}
34180776:	4b03      	ldr	r3, [pc, #12]	@ (34180784 <frame_dummy+0x10>)
34180778:	b11b      	cbz	r3, 34180782 <frame_dummy+0xe>
3418077a:	4903      	ldr	r1, [pc, #12]	@ (34180788 <frame_dummy+0x14>)
3418077c:	4803      	ldr	r0, [pc, #12]	@ (3418078c <frame_dummy+0x18>)
3418077e:	f3af 8000 	nop.w
34180782:	bd08      	pop	{r3, pc}
34180784:	00000000 	.word	0x00000000
34180788:	341c79dc 	.word	0x341c79dc
3418078c:	3418bab8 	.word	0x3418bab8

34180790 <__aeabi_uldivmod>:
34180790:	b953      	cbnz	r3, 341807a8 <__aeabi_uldivmod+0x18>
34180792:	b94a      	cbnz	r2, 341807a8 <__aeabi_uldivmod+0x18>
34180794:	2900      	cmp	r1, #0
34180796:	bf08      	it	eq
34180798:	2800      	cmpeq	r0, #0
3418079a:	bf1c      	itt	ne
3418079c:	f04f 31ff 	movne.w	r1, #4294967295	@ 0xffffffff
341807a0:	f04f 30ff 	movne.w	r0, #4294967295	@ 0xffffffff
341807a4:	f000 b9b2 	b.w	34180b0c <__aeabi_idiv0>
341807a8:	f1ad 0c08 	sub.w	ip, sp, #8
341807ac:	e96d ce04 	strd	ip, lr, [sp, #-16]!
341807b0:	f000 f806 	bl	341807c0 <__udivmoddi4>
341807b4:	f8dd e004 	ldr.w	lr, [sp, #4]
341807b8:	e9dd 2302 	ldrd	r2, r3, [sp, #8]
341807bc:	b004      	add	sp, #16
341807be:	4770      	bx	lr

341807c0 <__udivmoddi4>:
341807c0:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341807c4:	468c      	mov	ip, r1
341807c6:	9e09      	ldr	r6, [sp, #36]	@ 0x24
341807c8:	4604      	mov	r4, r0
341807ca:	460f      	mov	r7, r1
341807cc:	2b00      	cmp	r3, #0
341807ce:	d148      	bne.n	34180862 <__udivmoddi4+0xa2>
341807d0:	428a      	cmp	r2, r1
341807d2:	4615      	mov	r5, r2
341807d4:	d95e      	bls.n	34180894 <__udivmoddi4+0xd4>
341807d6:	fab2 f382 	clz	r3, r2
341807da:	b13b      	cbz	r3, 341807ec <__udivmoddi4+0x2c>
341807dc:	f1c3 0220 	rsb	r2, r3, #32
341807e0:	409f      	lsls	r7, r3
341807e2:	409d      	lsls	r5, r3
341807e4:	409c      	lsls	r4, r3
341807e6:	fa20 f202 	lsr.w	r2, r0, r2
341807ea:	4317      	orrs	r7, r2
341807ec:	ea4f 4e15 	mov.w	lr, r5, lsr #16
341807f0:	fa1f fc85 	uxth.w	ip, r5
341807f4:	0c22      	lsrs	r2, r4, #16
341807f6:	fbb7 f1fe 	udiv	r1, r7, lr
341807fa:	fb0e 7711 	mls	r7, lr, r1, r7
341807fe:	fb01 f00c 	mul.w	r0, r1, ip
34180802:	ea42 4207 	orr.w	r2, r2, r7, lsl #16
34180806:	4290      	cmp	r0, r2
34180808:	d907      	bls.n	3418081a <__udivmoddi4+0x5a>
3418080a:	18aa      	adds	r2, r5, r2
3418080c:	f101 37ff 	add.w	r7, r1, #4294967295	@ 0xffffffff
34180810:	d202      	bcs.n	34180818 <__udivmoddi4+0x58>
34180812:	4290      	cmp	r0, r2
34180814:	f200 8158 	bhi.w	34180ac8 <__udivmoddi4+0x308>
34180818:	4639      	mov	r1, r7
3418081a:	1a12      	subs	r2, r2, r0
3418081c:	b2a4      	uxth	r4, r4
3418081e:	fbb2 f0fe 	udiv	r0, r2, lr
34180822:	fb0e 2210 	mls	r2, lr, r0, r2
34180826:	fb00 fc0c 	mul.w	ip, r0, ip
3418082a:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
3418082e:	45a4      	cmp	ip, r4
34180830:	d90b      	bls.n	3418084a <__udivmoddi4+0x8a>
34180832:	192c      	adds	r4, r5, r4
34180834:	f100 32ff 	add.w	r2, r0, #4294967295	@ 0xffffffff
34180838:	bf2c      	ite	cs
3418083a:	2701      	movcs	r7, #1
3418083c:	2700      	movcc	r7, #0
3418083e:	45a4      	cmp	ip, r4
34180840:	d902      	bls.n	34180848 <__udivmoddi4+0x88>
34180842:	2f00      	cmp	r7, #0
34180844:	f000 8143 	beq.w	34180ace <__udivmoddi4+0x30e>
34180848:	4610      	mov	r0, r2
3418084a:	ea40 4001 	orr.w	r0, r0, r1, lsl #16
3418084e:	eba4 040c 	sub.w	r4, r4, ip
34180852:	2100      	movs	r1, #0
34180854:	b11e      	cbz	r6, 3418085e <__udivmoddi4+0x9e>
34180856:	40dc      	lsrs	r4, r3
34180858:	2300      	movs	r3, #0
3418085a:	e9c6 4300 	strd	r4, r3, [r6]
3418085e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180862:	428b      	cmp	r3, r1
34180864:	d906      	bls.n	34180874 <__udivmoddi4+0xb4>
34180866:	b10e      	cbz	r6, 3418086c <__udivmoddi4+0xac>
34180868:	e9c6 0100 	strd	r0, r1, [r6]
3418086c:	2100      	movs	r1, #0
3418086e:	4608      	mov	r0, r1
34180870:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180874:	fab3 f183 	clz	r1, r3
34180878:	2900      	cmp	r1, #0
3418087a:	d151      	bne.n	34180920 <__udivmoddi4+0x160>
3418087c:	4563      	cmp	r3, ip
3418087e:	f0c0 8116 	bcc.w	34180aae <__udivmoddi4+0x2ee>
34180882:	4282      	cmp	r2, r0
34180884:	f240 8113 	bls.w	34180aae <__udivmoddi4+0x2ee>
34180888:	4608      	mov	r0, r1
3418088a:	2e00      	cmp	r6, #0
3418088c:	d0e7      	beq.n	3418085e <__udivmoddi4+0x9e>
3418088e:	e9c6 4700 	strd	r4, r7, [r6]
34180892:	e7e4      	b.n	3418085e <__udivmoddi4+0x9e>
34180894:	2a00      	cmp	r2, #0
34180896:	f000 80af 	beq.w	341809f8 <__udivmoddi4+0x238>
3418089a:	fab2 f382 	clz	r3, r2
3418089e:	2b00      	cmp	r3, #0
341808a0:	f040 80c2 	bne.w	34180a28 <__udivmoddi4+0x268>
341808a4:	1a8a      	subs	r2, r1, r2
341808a6:	ea4f 4e15 	mov.w	lr, r5, lsr #16
341808aa:	b2af      	uxth	r7, r5
341808ac:	2101      	movs	r1, #1
341808ae:	0c20      	lsrs	r0, r4, #16
341808b0:	fbb2 fcfe 	udiv	ip, r2, lr
341808b4:	fb0e 221c 	mls	r2, lr, ip, r2
341808b8:	ea40 4202 	orr.w	r2, r0, r2, lsl #16
341808bc:	fb07 f00c 	mul.w	r0, r7, ip
341808c0:	4290      	cmp	r0, r2
341808c2:	d90e      	bls.n	341808e2 <__udivmoddi4+0x122>
341808c4:	18aa      	adds	r2, r5, r2
341808c6:	f10c 38ff 	add.w	r8, ip, #4294967295	@ 0xffffffff
341808ca:	bf2c      	ite	cs
341808cc:	f04f 0901 	movcs.w	r9, #1
341808d0:	f04f 0900 	movcc.w	r9, #0
341808d4:	4290      	cmp	r0, r2
341808d6:	d903      	bls.n	341808e0 <__udivmoddi4+0x120>
341808d8:	f1b9 0f00 	cmp.w	r9, #0
341808dc:	f000 80f0 	beq.w	34180ac0 <__udivmoddi4+0x300>
341808e0:	46c4      	mov	ip, r8
341808e2:	1a12      	subs	r2, r2, r0
341808e4:	b2a4      	uxth	r4, r4
341808e6:	fbb2 f0fe 	udiv	r0, r2, lr
341808ea:	fb0e 2210 	mls	r2, lr, r0, r2
341808ee:	fb00 f707 	mul.w	r7, r0, r7
341808f2:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
341808f6:	42a7      	cmp	r7, r4
341808f8:	d90e      	bls.n	34180918 <__udivmoddi4+0x158>
341808fa:	192c      	adds	r4, r5, r4
341808fc:	f100 32ff 	add.w	r2, r0, #4294967295	@ 0xffffffff
34180900:	bf2c      	ite	cs
34180902:	f04f 0e01 	movcs.w	lr, #1
34180906:	f04f 0e00 	movcc.w	lr, #0
3418090a:	42a7      	cmp	r7, r4
3418090c:	d903      	bls.n	34180916 <__udivmoddi4+0x156>
3418090e:	f1be 0f00 	cmp.w	lr, #0
34180912:	f000 80d2 	beq.w	34180aba <__udivmoddi4+0x2fa>
34180916:	4610      	mov	r0, r2
34180918:	1be4      	subs	r4, r4, r7
3418091a:	ea40 400c 	orr.w	r0, r0, ip, lsl #16
3418091e:	e799      	b.n	34180854 <__udivmoddi4+0x94>
34180920:	f1c1 0520 	rsb	r5, r1, #32
34180924:	408b      	lsls	r3, r1
34180926:	fa0c f401 	lsl.w	r4, ip, r1
3418092a:	fa00 f901 	lsl.w	r9, r0, r1
3418092e:	fa22 f705 	lsr.w	r7, r2, r5
34180932:	fa2c fc05 	lsr.w	ip, ip, r5
34180936:	408a      	lsls	r2, r1
34180938:	431f      	orrs	r7, r3
3418093a:	fa20 f305 	lsr.w	r3, r0, r5
3418093e:	0c38      	lsrs	r0, r7, #16
34180940:	4323      	orrs	r3, r4
34180942:	fa1f fe87 	uxth.w	lr, r7
34180946:	0c1c      	lsrs	r4, r3, #16
34180948:	fbbc f8f0 	udiv	r8, ip, r0
3418094c:	fb00 cc18 	mls	ip, r0, r8, ip
34180950:	ea44 440c 	orr.w	r4, r4, ip, lsl #16
34180954:	fb08 fc0e 	mul.w	ip, r8, lr
34180958:	45a4      	cmp	ip, r4
3418095a:	d90e      	bls.n	3418097a <__udivmoddi4+0x1ba>
3418095c:	193c      	adds	r4, r7, r4
3418095e:	f108 3aff 	add.w	sl, r8, #4294967295	@ 0xffffffff
34180962:	bf2c      	ite	cs
34180964:	f04f 0b01 	movcs.w	fp, #1
34180968:	f04f 0b00 	movcc.w	fp, #0
3418096c:	45a4      	cmp	ip, r4
3418096e:	d903      	bls.n	34180978 <__udivmoddi4+0x1b8>
34180970:	f1bb 0f00 	cmp.w	fp, #0
34180974:	f000 80b8 	beq.w	34180ae8 <__udivmoddi4+0x328>
34180978:	46d0      	mov	r8, sl
3418097a:	eba4 040c 	sub.w	r4, r4, ip
3418097e:	fa1f fc83 	uxth.w	ip, r3
34180982:	fbb4 f3f0 	udiv	r3, r4, r0
34180986:	fb00 4413 	mls	r4, r0, r3, r4
3418098a:	fb03 fe0e 	mul.w	lr, r3, lr
3418098e:	ea4c 4404 	orr.w	r4, ip, r4, lsl #16
34180992:	45a6      	cmp	lr, r4
34180994:	d90e      	bls.n	341809b4 <__udivmoddi4+0x1f4>
34180996:	193c      	adds	r4, r7, r4
34180998:	f103 30ff 	add.w	r0, r3, #4294967295	@ 0xffffffff
3418099c:	bf2c      	ite	cs
3418099e:	f04f 0c01 	movcs.w	ip, #1
341809a2:	f04f 0c00 	movcc.w	ip, #0
341809a6:	45a6      	cmp	lr, r4
341809a8:	d903      	bls.n	341809b2 <__udivmoddi4+0x1f2>
341809aa:	f1bc 0f00 	cmp.w	ip, #0
341809ae:	f000 809f 	beq.w	34180af0 <__udivmoddi4+0x330>
341809b2:	4603      	mov	r3, r0
341809b4:	ea43 4008 	orr.w	r0, r3, r8, lsl #16
341809b8:	eba4 040e 	sub.w	r4, r4, lr
341809bc:	fba0 ec02 	umull	lr, ip, r0, r2
341809c0:	4564      	cmp	r4, ip
341809c2:	4673      	mov	r3, lr
341809c4:	46e0      	mov	r8, ip
341809c6:	d302      	bcc.n	341809ce <__udivmoddi4+0x20e>
341809c8:	d107      	bne.n	341809da <__udivmoddi4+0x21a>
341809ca:	45f1      	cmp	r9, lr
341809cc:	d205      	bcs.n	341809da <__udivmoddi4+0x21a>
341809ce:	ebbe 0302 	subs.w	r3, lr, r2
341809d2:	eb6c 0c07 	sbc.w	ip, ip, r7
341809d6:	3801      	subs	r0, #1
341809d8:	46e0      	mov	r8, ip
341809da:	b15e      	cbz	r6, 341809f4 <__udivmoddi4+0x234>
341809dc:	ebb9 0203 	subs.w	r2, r9, r3
341809e0:	eb64 0408 	sbc.w	r4, r4, r8
341809e4:	fa04 f505 	lsl.w	r5, r4, r5
341809e8:	fa22 f301 	lsr.w	r3, r2, r1
341809ec:	40cc      	lsrs	r4, r1
341809ee:	431d      	orrs	r5, r3
341809f0:	e9c6 5400 	strd	r5, r4, [r6]
341809f4:	2100      	movs	r1, #0
341809f6:	e732      	b.n	3418085e <__udivmoddi4+0x9e>
341809f8:	0842      	lsrs	r2, r0, #1
341809fa:	462f      	mov	r7, r5
341809fc:	084b      	lsrs	r3, r1, #1
341809fe:	46ac      	mov	ip, r5
34180a00:	ea42 72c1 	orr.w	r2, r2, r1, lsl #31
34180a04:	46ae      	mov	lr, r5
34180a06:	07c4      	lsls	r4, r0, #31
34180a08:	0c11      	lsrs	r1, r2, #16
34180a0a:	b292      	uxth	r2, r2
34180a0c:	ea41 4103 	orr.w	r1, r1, r3, lsl #16
34180a10:	ea42 4201 	orr.w	r2, r2, r1, lsl #16
34180a14:	fbb1 f1f5 	udiv	r1, r1, r5
34180a18:	fbb3 f0f5 	udiv	r0, r3, r5
34180a1c:	231f      	movs	r3, #31
34180a1e:	eba2 020c 	sub.w	r2, r2, ip
34180a22:	ea41 4100 	orr.w	r1, r1, r0, lsl #16
34180a26:	e742      	b.n	341808ae <__udivmoddi4+0xee>
34180a28:	409d      	lsls	r5, r3
34180a2a:	f1c3 0220 	rsb	r2, r3, #32
34180a2e:	4099      	lsls	r1, r3
34180a30:	409c      	lsls	r4, r3
34180a32:	fa2c fc02 	lsr.w	ip, ip, r2
34180a36:	ea4f 4e15 	mov.w	lr, r5, lsr #16
34180a3a:	fa20 f202 	lsr.w	r2, r0, r2
34180a3e:	b2af      	uxth	r7, r5
34180a40:	fbbc f8fe 	udiv	r8, ip, lr
34180a44:	430a      	orrs	r2, r1
34180a46:	fb0e cc18 	mls	ip, lr, r8, ip
34180a4a:	0c11      	lsrs	r1, r2, #16
34180a4c:	ea41 410c 	orr.w	r1, r1, ip, lsl #16
34180a50:	fb08 fc07 	mul.w	ip, r8, r7
34180a54:	458c      	cmp	ip, r1
34180a56:	d950      	bls.n	34180afa <__udivmoddi4+0x33a>
34180a58:	1869      	adds	r1, r5, r1
34180a5a:	f108 30ff 	add.w	r0, r8, #4294967295	@ 0xffffffff
34180a5e:	bf2c      	ite	cs
34180a60:	f04f 0901 	movcs.w	r9, #1
34180a64:	f04f 0900 	movcc.w	r9, #0
34180a68:	458c      	cmp	ip, r1
34180a6a:	d902      	bls.n	34180a72 <__udivmoddi4+0x2b2>
34180a6c:	f1b9 0f00 	cmp.w	r9, #0
34180a70:	d030      	beq.n	34180ad4 <__udivmoddi4+0x314>
34180a72:	eba1 010c 	sub.w	r1, r1, ip
34180a76:	fbb1 f8fe 	udiv	r8, r1, lr
34180a7a:	fb08 fc07 	mul.w	ip, r8, r7
34180a7e:	fb0e 1118 	mls	r1, lr, r8, r1
34180a82:	b292      	uxth	r2, r2
34180a84:	ea42 4201 	orr.w	r2, r2, r1, lsl #16
34180a88:	4562      	cmp	r2, ip
34180a8a:	d234      	bcs.n	34180af6 <__udivmoddi4+0x336>
34180a8c:	18aa      	adds	r2, r5, r2
34180a8e:	f108 31ff 	add.w	r1, r8, #4294967295	@ 0xffffffff
34180a92:	bf2c      	ite	cs
34180a94:	f04f 0901 	movcs.w	r9, #1
34180a98:	f04f 0900 	movcc.w	r9, #0
34180a9c:	4562      	cmp	r2, ip
34180a9e:	d2be      	bcs.n	34180a1e <__udivmoddi4+0x25e>
34180aa0:	f1b9 0f00 	cmp.w	r9, #0
34180aa4:	d1bb      	bne.n	34180a1e <__udivmoddi4+0x25e>
34180aa6:	f1a8 0102 	sub.w	r1, r8, #2
34180aaa:	442a      	add	r2, r5
34180aac:	e7b7      	b.n	34180a1e <__udivmoddi4+0x25e>
34180aae:	1a84      	subs	r4, r0, r2
34180ab0:	eb6c 0203 	sbc.w	r2, ip, r3
34180ab4:	2001      	movs	r0, #1
34180ab6:	4617      	mov	r7, r2
34180ab8:	e6e7      	b.n	3418088a <__udivmoddi4+0xca>
34180aba:	442c      	add	r4, r5
34180abc:	3802      	subs	r0, #2
34180abe:	e72b      	b.n	34180918 <__udivmoddi4+0x158>
34180ac0:	f1ac 0c02 	sub.w	ip, ip, #2
34180ac4:	442a      	add	r2, r5
34180ac6:	e70c      	b.n	341808e2 <__udivmoddi4+0x122>
34180ac8:	3902      	subs	r1, #2
34180aca:	442a      	add	r2, r5
34180acc:	e6a5      	b.n	3418081a <__udivmoddi4+0x5a>
34180ace:	442c      	add	r4, r5
34180ad0:	3802      	subs	r0, #2
34180ad2:	e6ba      	b.n	3418084a <__udivmoddi4+0x8a>
34180ad4:	eba5 0c0c 	sub.w	ip, r5, ip
34180ad8:	f1a8 0002 	sub.w	r0, r8, #2
34180adc:	4461      	add	r1, ip
34180ade:	fbb1 f8fe 	udiv	r8, r1, lr
34180ae2:	fb08 fc07 	mul.w	ip, r8, r7
34180ae6:	e7ca      	b.n	34180a7e <__udivmoddi4+0x2be>
34180ae8:	f1a8 0802 	sub.w	r8, r8, #2
34180aec:	443c      	add	r4, r7
34180aee:	e744      	b.n	3418097a <__udivmoddi4+0x1ba>
34180af0:	3b02      	subs	r3, #2
34180af2:	443c      	add	r4, r7
34180af4:	e75e      	b.n	341809b4 <__udivmoddi4+0x1f4>
34180af6:	4641      	mov	r1, r8
34180af8:	e791      	b.n	34180a1e <__udivmoddi4+0x25e>
34180afa:	eba1 010c 	sub.w	r1, r1, ip
34180afe:	4640      	mov	r0, r8
34180b00:	fbb1 f8fe 	udiv	r8, r1, lr
34180b04:	fb08 fc07 	mul.w	ip, r8, r7
34180b08:	e7b9      	b.n	34180a7e <__udivmoddi4+0x2be>
34180b0a:	bf00      	nop

34180b0c <__aeabi_idiv0>:
34180b0c:	4770      	bx	lr
34180b0e:	bf00      	nop

34180b10 <strlen>:
34180b10:	4603      	mov	r3, r0
34180b12:	f813 2b01 	ldrb.w	r2, [r3], #1
34180b16:	2a00      	cmp	r2, #0
34180b18:	d1fb      	bne.n	34180b12 <strlen+0x2>
34180b1a:	1a18      	subs	r0, r3, r0
34180b1c:	3801      	subs	r0, #1
34180b1e:	4770      	bx	lr

34180b20 <cmsis_bench_run_all>:
34180b20:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34180b24:	2400      	movs	r4, #0
34180b26:	ed2d 8b08 	vpush	{d8-d11}
34180b2a:	2532      	movs	r5, #50	@ 0x32
34180b2c:	f04f 38ff 	mov.w	r8, #4294967295	@ 0xffffffff
34180b30:	4626      	mov	r6, r4
34180b32:	49c3      	ldr	r1, [pc, #780]	@ (34180e40 <cmsis_bench_run_all+0x320>)
34180b34:	4fc3      	ldr	r7, [pc, #780]	@ (34180e44 <cmsis_bench_run_all+0x324>)
34180b36:	f8d1 30fc 	ldr.w	r3, [r1, #252]	@ 0xfc
34180b3a:	b08b      	sub	sp, #44	@ 0x2c
34180b3c:	f043 7380 	orr.w	r3, r3, #16777216	@ 0x1000000
34180b40:	f8c1 30fc 	str.w	r3, [r1, #252]	@ 0xfc
34180b44:	607c      	str	r4, [r7, #4]
34180b46:	683b      	ldr	r3, [r7, #0]
34180b48:	4abf      	ldr	r2, [pc, #764]	@ (34180e48 <cmsis_bench_run_all+0x328>)
34180b4a:	f043 0301 	orr.w	r3, r3, #1
34180b4e:	f8df 9320 	ldr.w	r9, [pc, #800]	@ 34180e70 <cmsis_bench_run_all+0x350>
34180b52:	4611      	mov	r1, r2
34180b54:	48bd      	ldr	r0, [pc, #756]	@ (34180e4c <cmsis_bench_run_all+0x32c>)
34180b56:	603b      	str	r3, [r7, #0]
34180b58:	f009 f844 	bl	34189be4 <iprintf>
34180b5c:	f8d9 a010 	ldr.w	sl, [r9, #16]
34180b60:	47d0      	blx	sl
34180b62:	f3bf 8f4f 	dsb	sy
34180b66:	f3bf 8f6f 	isb	sy
34180b6a:	f8d9 3014 	ldr.w	r3, [r9, #20]
34180b6e:	f8d7 b004 	ldr.w	fp, [r7, #4]
34180b72:	4798      	blx	r3
34180b74:	f3bf 8f4f 	dsb	sy
34180b78:	f3bf 8f6f 	isb	sy
34180b7c:	687b      	ldr	r3, [r7, #4]
34180b7e:	eba3 030b 	sub.w	r3, r3, fp
34180b82:	191c      	adds	r4, r3, r4
34180b84:	f146 0600 	adc.w	r6, r6, #0
34180b88:	4598      	cmp	r8, r3
34180b8a:	bf28      	it	cs
34180b8c:	4698      	movcs	r8, r3
34180b8e:	3d01      	subs	r5, #1
34180b90:	d1e6      	bne.n	34180b60 <cmsis_bench_run_all+0x40>
34180b92:	4622      	mov	r2, r4
34180b94:	4633      	mov	r3, r6
34180b96:	ea52 531f 	lsrl	r2, r3, #20
34180b9a:	f3c4 0a13 	ubfx	sl, r4, #0, #20
34180b9e:	f3c2 0313 	ubfx	r3, r2, #0, #20
34180ba2:	f3c6 2e13 	ubfx	lr, r6, #8, #20
34180ba6:	4453      	add	r3, sl
34180ba8:	49a9      	ldr	r1, [pc, #676]	@ (34180e50 <cmsis_bench_run_all+0x330>)
34180baa:	4473      	add	r3, lr
34180bac:	eb03 7316 	add.w	r3, r3, r6, lsr #28
34180bb0:	fba1 2103 	umull	r2, r1, r1, r3
34180bb4:	08c9      	lsrs	r1, r1, #3
34180bb6:	eb01 0181 	add.w	r1, r1, r1, lsl #2
34180bba:	eb01 0181 	add.w	r1, r1, r1, lsl #2
34180bbe:	1a5b      	subs	r3, r3, r1
34180bc0:	f8df c29c 	ldr.w	ip, [pc, #668]	@ 34180e60 <cmsis_bench_run_all+0x340>
34180bc4:	1ae3      	subs	r3, r4, r3
34180bc6:	fb0c f103 	mul.w	r1, ip, r3
34180bca:	48a2      	ldr	r0, [pc, #648]	@ (34180e54 <cmsis_bench_run_all+0x334>)
34180bcc:	f166 0600 	sbc.w	r6, r6, #0
34180bd0:	fb00 1106 	mla	r1, r0, r6, r1
34180bd4:	fba3 4000 	umull	r4, r0, r3, r0
34180bd8:	4622      	mov	r2, r4
34180bda:	180b      	adds	r3, r1, r0
34180bdc:	ea52 035f 	lsrl	r2, r3, #1
34180be0:	ee07 2a90 	vmov	s15, r2
34180be4:	f8d9 7008 	ldr.w	r7, [r9, #8]
34180be8:	eeb8 aa67 	vcvt.f32.u32	s20, s15
34180bec:	9209      	str	r2, [sp, #36]	@ 0x24
34180bee:	2f00      	cmp	r7, #0
34180bf0:	f000 8118 	beq.w	34180e24 <cmsis_bench_run_all+0x304>
34180bf4:	f8df b26c 	ldr.w	fp, [pc, #620]	@ 34180e64 <cmsis_bench_run_all+0x344>
34180bf8:	46aa      	mov	sl, r5
34180bfa:	465e      	mov	r6, fp
34180bfc:	f8d9 4018 	ldr.w	r4, [r9, #24]
34180c00:	4650      	mov	r0, sl
34180c02:	47a0      	blx	r4
34180c04:	f10a 0a01 	add.w	sl, sl, #1
34180c08:	45ba      	cmp	sl, r7
34180c0a:	eca6 0a01 	vstmia	r6!, {s0}
34180c0e:	d1f7      	bne.n	34180c00 <cmsis_bench_run_all+0xe0>
34180c10:	ed9f 9b89 	vldr	d9, [pc, #548]	@ 34180e38 <cmsis_bench_run_all+0x318>
34180c14:	f04f 0a00 	mov.w	sl, #0
34180c18:	eeb0 8b49 	vmov.f64	d8, d9
34180c1c:	4650      	mov	r0, sl
34180c1e:	47a0      	blx	r4
34180c20:	ecbb 6a01 	vldmia	fp!, {s12}
34180c24:	eeb7 7ac0 	vcvt.f64.f32	d7, s0
34180c28:	eeb7 6ac6 	vcvt.f64.f32	d6, s12
34180c2c:	ee37 7b46 	vsub.f64	d7, d7, d6
34180c30:	eeb0 6bc7 	vabs.f64	d6, d7
34180c34:	eeb4 9bc6 	vcmpe.f64	d9, d6
34180c38:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34180c3c:	eeb5 7b40 	vcmp.f64	d7, #0.0
34180c40:	fe29 9b06 	vselge.f64	d9, d9, d6
34180c44:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34180c48:	f10a 0a01 	add.w	sl, sl, #1
34180c4c:	bf18      	it	ne
34180c4e:	3501      	addne	r5, #1
34180c50:	45ba      	cmp	sl, r7
34180c52:	eea7 8b07 	vfma.f64	d8, d7, d7
34180c56:	d3e1      	bcc.n	34180c1c <cmsis_bench_run_all+0xfc>
34180c58:	ee07 7a90 	vmov	s15, r7
34180c5c:	eeb8 bbe7 	vcvt.f64.s32	d11, s15
34180c60:	e9d9 1200 	ldrd	r1, r2, [r9]
34180c64:	ee8a 7a0a 	vdiv.f32	s14, s20, s20
34180c68:	eeb7 7ac7 	vcvt.f64.f32	d7, s14
34180c6c:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34180c6e:	ed8d 7b02 	vstr	d7, [sp, #8]
34180c72:	4879      	ldr	r0, [pc, #484]	@ (34180e58 <cmsis_bench_run_all+0x338>)
34180c74:	f8cd 8000 	str.w	r8, [sp]
34180c78:	f008 ffb4 	bl	34189be4 <iprintf>
34180c7c:	f8d9 300c 	ldr.w	r3, [r9, #12]
34180c80:	2b00      	cmp	r3, #0
34180c82:	f040 80b9 	bne.w	34180df8 <cmsis_bench_run_all+0x2d8>
34180c86:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180c8a:	ed8d 9b00 	vstr	d9, [sp]
34180c8e:	ec53 2b17 	vmov	r2, r3, d7
34180c92:	4872      	ldr	r0, [pc, #456]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180c94:	f008 ffa6 	bl	34189be4 <iprintf>
34180c98:	f8df b1d8 	ldr.w	fp, [pc, #472]	@ 34180e74 <cmsis_bench_run_all+0x354>
34180c9c:	f8df 91b4 	ldr.w	r9, [pc, #436]	@ 34180e54 <cmsis_bench_run_all+0x334>
34180ca0:	2400      	movs	r4, #0
34180ca2:	2532      	movs	r5, #50	@ 0x32
34180ca4:	f04f 36ff 	mov.w	r6, #4294967295	@ 0xffffffff
34180ca8:	4627      	mov	r7, r4
34180caa:	f85b 8f04 	ldr.w	r8, [fp, #4]!
34180cae:	f8df a194 	ldr.w	sl, [pc, #404]	@ 34180e44 <cmsis_bench_run_all+0x324>
34180cb2:	f8cd b024 	str.w	fp, [sp, #36]	@ 0x24
34180cb6:	f8d8 3010 	ldr.w	r3, [r8, #16]
34180cba:	4798      	blx	r3
34180cbc:	f3bf 8f4f 	dsb	sy
34180cc0:	f3bf 8f6f 	isb	sy
34180cc4:	f8d8 3014 	ldr.w	r3, [r8, #20]
34180cc8:	f8da b004 	ldr.w	fp, [sl, #4]
34180ccc:	4798      	blx	r3
34180cce:	f3bf 8f4f 	dsb	sy
34180cd2:	f3bf 8f6f 	isb	sy
34180cd6:	f8da 3004 	ldr.w	r3, [sl, #4]
34180cda:	eba3 030b 	sub.w	r3, r3, fp
34180cde:	191c      	adds	r4, r3, r4
34180ce0:	f147 0700 	adc.w	r7, r7, #0
34180ce4:	429e      	cmp	r6, r3
34180ce6:	bf28      	it	cs
34180ce8:	461e      	movcs	r6, r3
34180cea:	3d01      	subs	r5, #1
34180cec:	d1e3      	bne.n	34180cb6 <cmsis_bench_run_all+0x196>
34180cee:	f8d8 2008 	ldr.w	r2, [r8, #8]
34180cf2:	9404      	str	r4, [sp, #16]
34180cf4:	9705      	str	r7, [sp, #20]
34180cf6:	f8dd b024 	ldr.w	fp, [sp, #36]	@ 0x24
34180cfa:	9209      	str	r2, [sp, #36]	@ 0x24
34180cfc:	e9dd 2304 	ldrd	r2, r3, [sp, #16]
34180d00:	ea52 531f 	lsrl	r2, r3, #20
34180d04:	f3c4 0113 	ubfx	r1, r4, #0, #20
34180d08:	f3c2 0c13 	ubfx	ip, r2, #0, #20
34180d0c:	f3c7 2013 	ubfx	r0, r7, #8, #20
34180d10:	4461      	add	r1, ip
34180d12:	e9cd 2304 	strd	r2, r3, [sp, #16]
34180d16:	4401      	add	r1, r0
34180d18:	4b4d      	ldr	r3, [pc, #308]	@ (34180e50 <cmsis_bench_run_all+0x330>)
34180d1a:	eb01 7117 	add.w	r1, r1, r7, lsr #28
34180d1e:	fba3 c001 	umull	ip, r0, r3, r1
34180d22:	08c0      	lsrs	r0, r0, #3
34180d24:	eb00 0080 	add.w	r0, r0, r0, lsl #2
34180d28:	eb00 0080 	add.w	r0, r0, r0, lsl #2
34180d2c:	1a09      	subs	r1, r1, r0
34180d2e:	484c      	ldr	r0, [pc, #304]	@ (34180e60 <cmsis_bench_run_all+0x340>)
34180d30:	1a61      	subs	r1, r4, r1
34180d32:	fb00 f001 	mul.w	r0, r0, r1
34180d36:	f167 0300 	sbc.w	r3, r7, #0
34180d3a:	fb09 0303 	mla	r3, r9, r3, r0
34180d3e:	fba1 1009 	umull	r1, r0, r1, r9
34180d42:	4403      	add	r3, r0
34180d44:	9106      	str	r1, [sp, #24]
34180d46:	9307      	str	r3, [sp, #28]
34180d48:	e9dd 2306 	ldrd	r2, r3, [sp, #24]
34180d4c:	ea52 035f 	lsrl	r2, r3, #1
34180d50:	e9cd 2306 	strd	r2, r3, [sp, #24]
34180d54:	4613      	mov	r3, r2
34180d56:	9a09      	ldr	r2, [sp, #36]	@ 0x24
34180d58:	2a00      	cmp	r2, #0
34180d5a:	d05c      	beq.n	34180e16 <cmsis_bench_run_all+0x2f6>
34180d5c:	ed9f 9b36 	vldr	d9, [pc, #216]	@ 34180e38 <cmsis_bench_run_all+0x318>
34180d60:	462c      	mov	r4, r5
34180d62:	eeb0 8b49 	vmov.f64	d8, d9
34180d66:	469a      	mov	sl, r3
34180d68:	4f3e      	ldr	r7, [pc, #248]	@ (34180e64 <cmsis_bench_run_all+0x344>)
34180d6a:	4620      	mov	r0, r4
34180d6c:	f8d8 3018 	ldr.w	r3, [r8, #24]
34180d70:	4798      	blx	r3
34180d72:	ecb7 7a01 	vldmia	r7!, {s14}
34180d76:	eeb7 0ac0 	vcvt.f64.f32	d0, s0
34180d7a:	eeb7 7ac7 	vcvt.f64.f32	d7, s14
34180d7e:	ee30 0b47 	vsub.f64	d0, d0, d7
34180d82:	eeb0 7bc0 	vabs.f64	d7, d0
34180d86:	eeb4 9bc7 	vcmpe.f64	d9, d7
34180d8a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34180d8e:	eeb5 0b40 	vcmp.f64	d0, #0.0
34180d92:	fe29 9b07 	vselge.f64	d9, d9, d7
34180d96:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34180d9a:	f8d8 2008 	ldr.w	r2, [r8, #8]
34180d9e:	f104 0401 	add.w	r4, r4, #1
34180da2:	bf18      	it	ne
34180da4:	3501      	addne	r5, #1
34180da6:	4294      	cmp	r4, r2
34180da8:	eea0 8b00 	vfma.f64	d8, d0, d0
34180dac:	d3dd      	bcc.n	34180d6a <cmsis_bench_run_all+0x24a>
34180dae:	ee07 2a90 	vmov	s15, r2
34180db2:	4653      	mov	r3, sl
34180db4:	eeb8 bbe7 	vcvt.f64.s32	d11, s15
34180db8:	e9d8 1200 	ldrd	r1, r2, [r8]
34180dbc:	ee07 3a90 	vmov	s15, r3
34180dc0:	eef8 7a67 	vcvt.f32.u32	s15, s15
34180dc4:	ee8a 7a27 	vdiv.f32	s14, s20, s15
34180dc8:	eeb7 7ac7 	vcvt.f64.f32	d7, s14
34180dcc:	4822      	ldr	r0, [pc, #136]	@ (34180e58 <cmsis_bench_run_all+0x338>)
34180dce:	ed8d 7b02 	vstr	d7, [sp, #8]
34180dd2:	9600      	str	r6, [sp, #0]
34180dd4:	f008 ff06 	bl	34189be4 <iprintf>
34180dd8:	f8d8 300c 	ldr.w	r3, [r8, #12]
34180ddc:	b18b      	cbz	r3, 34180e02 <cmsis_bench_run_all+0x2e2>
34180dde:	4629      	mov	r1, r5
34180de0:	4821      	ldr	r0, [pc, #132]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180de2:	f008 feff 	bl	34189be4 <iprintf>
34180de6:	4b21      	ldr	r3, [pc, #132]	@ (34180e6c <cmsis_bench_run_all+0x34c>)
34180de8:	459b      	cmp	fp, r3
34180dea:	f47f af59 	bne.w	34180ca0 <cmsis_bench_run_all+0x180>
34180dee:	b00b      	add	sp, #44	@ 0x2c
34180df0:	ecbd 8b08 	vpop	{d8-d11}
34180df4:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180df8:	4629      	mov	r1, r5
34180dfa:	481b      	ldr	r0, [pc, #108]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180dfc:	f008 fef2 	bl	34189be4 <iprintf>
34180e00:	e74a      	b.n	34180c98 <cmsis_bench_run_all+0x178>
34180e02:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180e06:	ed8d 9b00 	vstr	d9, [sp]
34180e0a:	ec53 2b17 	vmov	r2, r3, d7
34180e0e:	4813      	ldr	r0, [pc, #76]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180e10:	f008 fee8 	bl	34189be4 <iprintf>
34180e14:	e7e7      	b.n	34180de6 <cmsis_bench_run_all+0x2c6>
34180e16:	ed9f bb08 	vldr	d11, [pc, #32]	@ 34180e38 <cmsis_bench_run_all+0x318>
34180e1a:	eeb0 9b4b 	vmov.f64	d9, d11
34180e1e:	eeb0 8b4b 	vmov.f64	d8, d11
34180e22:	e7c9      	b.n	34180db8 <cmsis_bench_run_all+0x298>
34180e24:	ed9f bb04 	vldr	d11, [pc, #16]	@ 34180e38 <cmsis_bench_run_all+0x318>
34180e28:	eeb0 9b4b 	vmov.f64	d9, d11
34180e2c:	eeb0 8b4b 	vmov.f64	d8, d11
34180e30:	e716      	b.n	34180c60 <cmsis_bench_run_all+0x140>
34180e32:	bf00      	nop
34180e34:	f3af 8000 	nop.w
	...
34180e40:	e000ed00 	.word	0xe000ed00
34180e44:	e0001000 	.word	0xe0001000
34180e48:	3418bad0 	.word	0x3418bad0
34180e4c:	3418bad8 	.word	0x3418bad8
34180e50:	51eb851f 	.word	0x51eb851f
34180e54:	c28f5c29 	.word	0xc28f5c29
34180e58:	3418bb34 	.word	0x3418bb34
34180e5c:	3418bb50 	.word	0x3418bb50
34180e60:	8f5c28f5 	.word	0x8f5c28f5
34180e64:	341c79f8 	.word	0x341c79f8
34180e68:	3418bb48 	.word	0x3418bb48
34180e6c:	3418bc04 	.word	0x3418bc04
34180e70:	3418bc40 	.word	0x3418bc40
34180e74:	3418bbf8 	.word	0x3418bbf8

34180e78 <__io_putchar>:
34180e78:	b500      	push	{lr}
34180e7a:	b083      	sub	sp, #12
34180e7c:	9001      	str	r0, [sp, #4]
34180e7e:	f64f 73ff 	movw	r3, #65535	@ 0xffff
34180e82:	2201      	movs	r2, #1
34180e84:	a901      	add	r1, sp, #4
34180e86:	4803      	ldr	r0, [pc, #12]	@ (34180e94 <__io_putchar+0x1c>)
34180e88:	f007 f846 	bl	34187f18 <HAL_UART_Transmit>
34180e8c:	9801      	ldr	r0, [sp, #4]
34180e8e:	b003      	add	sp, #12
34180e90:	bd00      	pop	{pc}
34180e92:	bf00      	nop
34180e94:	341cb5f8 	.word	0x341cb5f8

34180e98 <Error_Handler>:
34180e98:	2001      	movs	r0, #1
34180e9a:	b508      	push	{r3, lr}
34180e9c:	f007 fc8e 	bl	341887bc <BSP_LED_On>
34180ea0:	e7fe      	b.n	34180ea0 <Error_Handler+0x8>
34180ea2:	bf00      	nop
34180ea4:	0000      	movs	r0, r0
	...

34180ea8 <SystemClock_Config>:
34180ea8:	b530      	push	{r4, r5, lr}
34180eaa:	b0b7      	sub	sp, #220	@ 0xdc
34180eac:	2298      	movs	r2, #152	@ 0x98
34180eae:	2100      	movs	r1, #0
34180eb0:	a810      	add	r0, sp, #64	@ 0x40
34180eb2:	f008 ffdd 	bl	34189e70 <memset>
34180eb6:	2240      	movs	r2, #64	@ 0x40
34180eb8:	2100      	movs	r1, #0
34180eba:	4668      	mov	r0, sp
34180ebc:	f008 ffd8 	bl	34189e70 <memset>
34180ec0:	2000      	movs	r0, #0
34180ec2:	f001 fab9 	bl	34182438 <HAL_PWREx_ConfigSupply>
34180ec6:	2800      	cmp	r0, #0
34180ec8:	d159      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180eca:	f001 facf 	bl	3418246c <HAL_PWREx_ControlVoltageScaling>
34180ece:	4603      	mov	r3, r0
34180ed0:	2800      	cmp	r0, #0
34180ed2:	d154      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180ed4:	2102      	movs	r1, #2
34180ed6:	2208      	movs	r2, #8
34180ed8:	a810      	add	r0, sp, #64	@ 0x40
34180eda:	e9cd 3314 	strd	r3, r3, [sp, #80]	@ 0x50
34180ede:	931a      	str	r3, [sp, #104]	@ 0x68
34180ee0:	9321      	str	r3, [sp, #132]	@ 0x84
34180ee2:	9328      	str	r3, [sp, #160]	@ 0xa0
34180ee4:	932f      	str	r3, [sp, #188]	@ 0xbc
34180ee6:	9110      	str	r1, [sp, #64]	@ 0x40
34180ee8:	9213      	str	r2, [sp, #76]	@ 0x4c
34180eea:	f001 fc1d 	bl	34182728 <HAL_RCC_OscConfig>
34180eee:	2800      	cmp	r0, #0
34180ef0:	d145      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180ef2:	4668      	mov	r0, sp
34180ef4:	f002 fae8 	bl	341834c8 <HAL_RCC_GetClockConfig>
34180ef8:	9b01      	ldr	r3, [sp, #4]
34180efa:	f5b3 3f40 	cmp.w	r3, #196608	@ 0x30000
34180efe:	d033      	beq.n	34180f68 <SystemClock_Config+0xc0>
34180f00:	9b02      	ldr	r3, [sp, #8]
34180f02:	f1b3 7f40 	cmp.w	r3, #50331648	@ 0x3000000
34180f06:	d02f      	beq.n	34180f68 <SystemClock_Config+0xc0>
34180f08:	ed9f 6b1f 	vldr	d6, [pc, #124]	@ 34180f88 <SystemClock_Config+0xe0>
34180f0c:	ed9f 7b20 	vldr	d7, [pc, #128]	@ 34180f90 <SystemClock_Config+0xe8>
34180f10:	2300      	movs	r3, #0
34180f12:	ed8d 7f1a 	vstrw.32	q3, [sp, #104]
34180f16:	ed9f 6b20 	vldr	d6, [pc, #128]	@ 34180f98 <SystemClock_Config+0xf0>
34180f1a:	ed9f 7b21 	vldr	d7, [pc, #132]	@ 34180fa0 <SystemClock_Config+0xf8>
34180f1e:	a810      	add	r0, sp, #64	@ 0x40
34180f20:	ed8d 7f1e 	vstrw.32	q3, [sp, #120]
34180f24:	9310      	str	r3, [sp, #64]	@ 0x40
34180f26:	9328      	str	r3, [sp, #160]	@ 0xa0
34180f28:	932f      	str	r3, [sp, #188]	@ 0xbc
34180f2a:	f001 fbfd 	bl	34182728 <HAL_RCC_OscConfig>
34180f2e:	bb30      	cbnz	r0, 34180f7e <SystemClock_Config+0xd6>
34180f30:	ed9f 6b1d 	vldr	d6, [pc, #116]	@ 34180fa8 <SystemClock_Config+0x100>
34180f34:	ed9f 7b1e 	vldr	d7, [pc, #120]	@ 34180fb0 <SystemClock_Config+0x108>
34180f38:	ed8d 7f00 	vstrw.32	q3, [sp, #0]
34180f3c:	ef80 6050 	vmov.i32	q3, #0	@ 0x00000000
34180f40:	ed8d 7f04 	vstrw.32	q3, [sp, #16]
34180f44:	ed9f 6b1c 	vldr	d6, [pc, #112]	@ 34180fb8 <SystemClock_Config+0x110>
34180f48:	ed9f 7b1d 	vldr	d7, [pc, #116]	@ 34180fc0 <SystemClock_Config+0x118>
34180f4c:	ed8d 7f08 	vstrw.32	q3, [sp, #32]
34180f50:	ed9f 6b1d 	vldr	d6, [pc, #116]	@ 34180fc8 <SystemClock_Config+0x120>
34180f54:	ed9f 7b1e 	vldr	d7, [pc, #120]	@ 34180fd0 <SystemClock_Config+0x128>
34180f58:	4668      	mov	r0, sp
34180f5a:	ed8d 7f0c 	vstrw.32	q3, [sp, #48]
34180f5e:	f002 f8eb 	bl	34183138 <HAL_RCC_ClockConfig>
34180f62:	b960      	cbnz	r0, 34180f7e <SystemClock_Config+0xd6>
34180f64:	b037      	add	sp, #220	@ 0xdc
34180f66:	bd30      	pop	{r4, r5, pc}
34180f68:	2403      	movs	r4, #3
34180f6a:	2500      	movs	r5, #0
34180f6c:	2300      	movs	r3, #0
34180f6e:	4668      	mov	r0, sp
34180f70:	e9cd 4500 	strd	r4, r5, [sp]
34180f74:	9302      	str	r3, [sp, #8]
34180f76:	f002 f8df 	bl	34183138 <HAL_RCC_ClockConfig>
34180f7a:	2800      	cmp	r0, #0
34180f7c:	d0c4      	beq.n	34180f08 <SystemClock_Config+0x60>
34180f7e:	f7ff ff8b 	bl	34180e98 <Error_Handler>
34180f82:	bf00      	nop
34180f84:	f3af 8000 	nop.w
34180f88:	00000002 	.word	0x00000002
34180f8c:	00000000 	.word	0x00000000
34180f90:	00000004 	.word	0x00000004
34180f94:	00000000 	.word	0x00000000
34180f98:	0000004b 	.word	0x0000004b
34180f9c:	00000001 	.word	0x00000001
34180fa0:	00000001 	.word	0x00000001
34180fa4:	00000000 	.word	0x00000000
34180fa8:	0000007f 	.word	0x0000007f
34180fac:	00030000 	.word	0x00030000
34180fb0:	03000000 	.word	0x03000000
34180fb4:	00200000 	.word	0x00200000
34180fb8:	00000000 	.word	0x00000000
34180fbc:	00000002 	.word	0x00000002
34180fc0:	00000000 	.word	0x00000000
34180fc4:	00000003 	.word	0x00000003
34180fc8:	00000000 	.word	0x00000000
34180fcc:	00000004 	.word	0x00000004
34180fd0:	00000000 	.word	0x00000000
34180fd4:	00000003 	.word	0x00000003

34180fd8 <main>:
34180fd8:	b500      	push	{lr}
34180fda:	4a5f      	ldr	r2, [pc, #380]	@ (34181158 <main+0x180>)
34180fdc:	b089      	sub	sp, #36	@ 0x24
34180fde:	6953      	ldr	r3, [r2, #20]
34180fe0:	f413 3300 	ands.w	r3, r3, #131072	@ 0x20000
34180fe4:	d111      	bne.n	3418100a <main+0x32>
34180fe6:	f3bf 8f4f 	dsb	sy
34180fea:	f3bf 8f6f 	isb	sy
34180fee:	f8c2 3250 	str.w	r3, [r2, #592]	@ 0x250
34180ff2:	f3bf 8f4f 	dsb	sy
34180ff6:	f3bf 8f6f 	isb	sy
34180ffa:	6953      	ldr	r3, [r2, #20]
34180ffc:	f443 3300 	orr.w	r3, r3, #131072	@ 0x20000
34181000:	6153      	str	r3, [r2, #20]
34181002:	f3bf 8f4f 	dsb	sy
34181006:	f3bf 8f6f 	isb	sy
3418100a:	4853      	ldr	r0, [pc, #332]	@ (34181158 <main+0x180>)
3418100c:	6943      	ldr	r3, [r0, #20]
3418100e:	f413 3380 	ands.w	r3, r3, #65536	@ 0x10000
34181012:	d12a      	bne.n	3418106a <main+0x92>
34181014:	f8c0 3084 	str.w	r3, [r0, #132]	@ 0x84
34181018:	f3bf 8f4f 	dsb	sy
3418101c:	f643 75e0 	movw	r5, #16352	@ 0x3fe0
34181020:	f8d0 4080 	ldr.w	r4, [r0, #128]	@ 0x80
34181024:	f3c4 3c4e 	ubfx	ip, r4, #13, #15
34181028:	ea4f 1c4c 	mov.w	ip, ip, lsl #5
3418102c:	f3c4 04c9 	ubfx	r4, r4, #3, #10
34181030:	f104 0e01 	add.w	lr, r4, #1
34181034:	4623      	mov	r3, r4
34181036:	f04e e001 	dls	lr, lr
3418103a:	ea0c 0105 	and.w	r1, ip, r5
3418103e:	ea41 7283 	orr.w	r2, r1, r3, lsl #30
34181042:	f8c0 2260 	str.w	r2, [r0, #608]	@ 0x260
34181046:	3b01      	subs	r3, #1
34181048:	f00f c807 	le	lr, 3418103e <main+0x66>
3418104c:	f1ac 0c20 	sub.w	ip, ip, #32
34181050:	f11c 0f20 	cmn.w	ip, #32
34181054:	d1ec      	bne.n	34181030 <main+0x58>
34181056:	f3bf 8f4f 	dsb	sy
3418105a:	6943      	ldr	r3, [r0, #20]
3418105c:	f443 3380 	orr.w	r3, r3, #65536	@ 0x10000
34181060:	6143      	str	r3, [r0, #20]
34181062:	f3bf 8f4f 	dsb	sy
34181066:	f3bf 8f6f 	isb	sy
3418106a:	2400      	movs	r4, #0
3418106c:	f000 ff5a 	bl	34181f24 <HAL_Init>
34181070:	f7ff ff1a 	bl	34180ea8 <SystemClock_Config>
34181074:	2001      	movs	r0, #1
34181076:	f007 fb6f 	bl	34188758 <BSP_LED_Init>
3418107a:	2210      	movs	r2, #16
3418107c:	e9cd 4402 	strd	r4, r4, [sp, #8]
34181080:	e9cd 4404 	strd	r4, r4, [sp, #16]
34181084:	4b35      	ldr	r3, [pc, #212]	@ (3418115c <main+0x184>)
34181086:	9406      	str	r4, [sp, #24]
34181088:	f8c3 2a5c 	str.w	r2, [r3, #2652]	@ 0xa5c
3418108c:	f8d3 325c 	ldr.w	r3, [r3, #604]	@ 0x25c
34181090:	4622      	mov	r2, r4
34181092:	f44f 6100 	mov.w	r1, #2048	@ 0x800
34181096:	4832      	ldr	r0, [pc, #200]	@ (34181160 <main+0x188>)
34181098:	9301      	str	r3, [sp, #4]
3418109a:	9b01      	ldr	r3, [sp, #4]
3418109c:	f001 f9c6 	bl	3418242c <HAL_GPIO_WritePin>
341810a0:	ed9f 6b21 	vldr	d6, [pc, #132]	@ 34181128 <main+0x150>
341810a4:	ed9f 7b22 	vldr	d7, [pc, #136]	@ 34181130 <main+0x158>
341810a8:	ad02      	add	r5, sp, #8
341810aa:	4629      	mov	r1, r5
341810ac:	482c      	ldr	r0, [pc, #176]	@ (34181160 <main+0x188>)
341810ae:	ed8d 7f02 	vstrw.32	q3, [sp, #8]
341810b2:	f000 ffc1 	bl	34182038 <HAL_GPIO_Init>
341810b6:	4b2b      	ldr	r3, [pc, #172]	@ (34181164 <main+0x18c>)
341810b8:	ed9f 4b1f 	vldr	d4, [pc, #124]	@ 34181138 <main+0x160>
341810bc:	ed9f 5b20 	vldr	d5, [pc, #128]	@ 34181140 <main+0x168>
341810c0:	461d      	mov	r5, r3
341810c2:	ed9f 6b21 	vldr	d6, [pc, #132]	@ 34181148 <main+0x170>
341810c6:	ed9f 7b22 	vldr	d7, [pc, #136]	@ 34181150 <main+0x178>
341810ca:	4927      	ldr	r1, [pc, #156]	@ (34181168 <main+0x190>)
341810cc:	4618      	mov	r0, r3
341810ce:	e9c3 4409 	strd	r4, r4, [r3, #36]	@ 0x24
341810d2:	f843 1b04 	str.w	r1, [r3], #4
341810d6:	ed83 5f00 	vstrw.32	q2, [r3, #0]
341810da:	ed85 7f05 	vstrw.32	q3, [r5, #20]
341810de:	f007 f933 	bl	34188348 <HAL_UART_Init>
341810e2:	4601      	mov	r1, r0
341810e4:	b9d8      	cbnz	r0, 3418111e <main+0x146>
341810e6:	481f      	ldr	r0, [pc, #124]	@ (34181164 <main+0x18c>)
341810e8:	f007 faae 	bl	34188648 <HAL_UARTEx_SetTxFifoThreshold>
341810ec:	4601      	mov	r1, r0
341810ee:	b9b0      	cbnz	r0, 3418111e <main+0x146>
341810f0:	481c      	ldr	r0, [pc, #112]	@ (34181164 <main+0x18c>)
341810f2:	f007 faed 	bl	341886d0 <HAL_UARTEx_SetRxFifoThreshold>
341810f6:	b990      	cbnz	r0, 3418111e <main+0x146>
341810f8:	481a      	ldr	r0, [pc, #104]	@ (34181164 <main+0x18c>)
341810fa:	f007 fa87 	bl	3418860c <HAL_UARTEx_DisableFifoMode>
341810fe:	b970      	cbnz	r0, 3418111e <main+0x146>
34181100:	481a      	ldr	r0, [pc, #104]	@ (3418116c <main+0x194>)
34181102:	f008 fdd7 	bl	34189cb4 <puts>
34181106:	f001 ffc7 	bl	34183098 <HAL_RCC_GetCpuClockFreq>
3418110a:	4601      	mov	r1, r0
3418110c:	4818      	ldr	r0, [pc, #96]	@ (34181170 <main+0x198>)
3418110e:	f008 fd69 	bl	34189be4 <iprintf>
34181112:	f7ff fd05 	bl	34180b20 <cmsis_bench_run_all>
34181116:	4817      	ldr	r0, [pc, #92]	@ (34181174 <main+0x19c>)
34181118:	f008 fdcc 	bl	34189cb4 <puts>
3418111c:	e7fe      	b.n	3418111c <main+0x144>
3418111e:	f7ff febb 	bl	34180e98 <Error_Handler>
34181122:	bf00      	nop
34181124:	f3af 8000 	nop.w
34181128:	00000800 	.word	0x00000800
3418112c:	00000001 	.word	0x00000001
	...
34181138:	0001c200 	.word	0x0001c200
	...
34181144:	00000600 	.word	0x00000600
34181148:	0000000c 	.word	0x0000000c
	...
34181158:	e000ed00 	.word	0xe000ed00
3418115c:	56028000 	.word	0x56028000
34181160:	56021000 	.word	0x56021000
34181164:	341cb5f8 	.word	0x341cb5f8
34181168:	52001000 	.word	0x52001000
3418116c:	3418bb60 	.word	0x3418bb60
34181170:	3418bb6c 	.word	0x3418bb6c
34181174:	3418bb84 	.word	0x3418bb84

34181178 <out>:
34181178:	4b03      	ldr	r3, [pc, #12]	@ (34181188 <out+0x10>)
3418117a:	eb03 0340 	add.w	r3, r3, r0, lsl #1
3418117e:	ed93 0900 	vldr.16	s0, [r3]
34181182:	eeb2 0a40 	vcvtb.f32.f16	s0, s0
34181186:	4770      	bx	lr
34181188:	341ce138 	.word	0x341ce138

3418118c <run_cmsis>:
3418118c:	f240 0300 	movw	r3, #0
34181190:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181194:	ed2d 8b04 	vpush	{d8-d9}
34181198:	ee08 3990 	vmov.f16	s17, r3
3418119c:	eddf 9a48 	vldr	s19, [pc, #288]	@ 341812c0 <run_cmsis+0x134>
341811a0:	ed9f 9a48 	vldr	s18, [pc, #288]	@ 341812c4 <run_cmsis+0x138>
341811a4:	f8df a128 	ldr.w	sl, [pc, #296]	@ 341812d0 <run_cmsis+0x144>
341811a8:	f8df 913c 	ldr.w	r9, [pc, #316]	@ 341812e8 <run_cmsis+0x15c>
341811ac:	b083      	sub	sp, #12
341811ae:	f04f 0b00 	mov.w	fp, #0
341811b2:	4e45      	ldr	r6, [pc, #276]	@ (341812c8 <run_cmsis+0x13c>)
341811b4:	4f45      	ldr	r7, [pc, #276]	@ (341812cc <run_cmsis+0x140>)
341811b6:	f8da 1000 	ldr.w	r1, [sl]
341811ba:	2220      	movs	r2, #32
341811bc:	4630      	mov	r0, r6
341811be:	f007 ff3b 	bl	34189038 <arm_euclidean_distance_f16>
341811c2:	4b43      	ldr	r3, [pc, #268]	@ (341812d0 <run_cmsis+0x144>)
341811c4:	2401      	movs	r4, #1
341811c6:	461d      	mov	r5, r3
341811c8:	f04f 0800 	mov.w	r8, #0
341811cc:	469a      	mov	sl, r3
341811ce:	eeb0 8a40 	vmov.f32	s16, s0
341811d2:	9301      	str	r3, [sp, #4]
341811d4:	2220      	movs	r2, #32
341811d6:	4630      	mov	r0, r6
341811d8:	f855 1f04 	ldr.w	r1, [r5, #4]!
341811dc:	f007 ff2c 	bl	34189038 <arm_euclidean_distance_f16>
341811e0:	eef2 7a48 	vcvtb.f32.f16	s15, s16
341811e4:	eeb2 7a40 	vcvtb.f32.f16	s14, s0
341811e8:	eeb4 7ae7 	vcmpe.f32	s14, s15
341811ec:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341811f0:	d502      	bpl.n	341811f8 <run_cmsis+0x6c>
341811f2:	46a0      	mov	r8, r4
341811f4:	eeb0 8a40 	vmov.f32	s16, s0
341811f8:	3401      	adds	r4, #1
341811fa:	2c09      	cmp	r4, #9
341811fc:	d1ea      	bne.n	341811d4 <run_cmsis+0x48>
341811fe:	687b      	ldr	r3, [r7, #4]
34181200:	4631      	mov	r1, r6
34181202:	4543      	cmp	r3, r8
34181204:	ea5b 9b0b 	cinc	fp, fp, ne
34181208:	f859 3028 	ldr.w	r3, [r9, r8, lsl #2]
3418120c:	f847 8f04 	str.w	r8, [r7, #4]!
34181210:	3301      	adds	r3, #1
34181212:	f849 3028 	str.w	r3, [r9, r8, lsl #2]
34181216:	4b2f      	ldr	r3, [pc, #188]	@ (341812d4 <run_cmsis+0x148>)
34181218:	3640      	adds	r6, #64	@ 0x40
3418121a:	eb03 1288 	add.w	r2, r3, r8, lsl #6
3418121e:	4610      	mov	r0, r2
34181220:	2320      	movs	r3, #32
34181222:	f007 fe71 	bl	34188f08 <arm_add_f16>
34181226:	4b2c      	ldr	r3, [pc, #176]	@ (341812d8 <run_cmsis+0x14c>)
34181228:	429e      	cmp	r6, r3
3418122a:	d1c4      	bne.n	341811b6 <run_cmsis+0x2a>
3418122c:	4c2b      	ldr	r4, [pc, #172]	@ (341812dc <run_cmsis+0x150>)
3418122e:	4d29      	ldr	r5, [pc, #164]	@ (341812d4 <run_cmsis+0x148>)
34181230:	9e01      	ldr	r6, [sp, #4]
34181232:	f854 3f04 	ldr.w	r3, [r4, #4]!
34181236:	2b00      	cmp	r3, #0
34181238:	dc24      	bgt.n	34181284 <run_cmsis+0xf8>
3418123a:	4628      	mov	r0, r5
3418123c:	2120      	movs	r1, #32
3418123e:	eeb0 0a68 	vmov.f32	s0, s17
34181242:	f007 ff91 	bl	34189168 <arm_fill_f16>
34181246:	2300      	movs	r3, #0
34181248:	6023      	str	r3, [r4, #0]
3418124a:	4b25      	ldr	r3, [pc, #148]	@ (341812e0 <run_cmsis+0x154>)
3418124c:	3540      	adds	r5, #64	@ 0x40
3418124e:	429c      	cmp	r4, r3
34181250:	f106 0604 	add.w	r6, r6, #4
34181254:	d1ed      	bne.n	34181232 <run_cmsis+0xa6>
34181256:	ee07 ba90 	vmov	s15, fp
3418125a:	eef8 7a67 	vcvt.f32.u32	s15, s15
3418125e:	ee87 7aa9 	vdiv.f32	s14, s15, s19
34181262:	eeb4 7ac9 	vcmpe.f32	s14, s18
34181266:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418126a:	4a1e      	ldr	r2, [pc, #120]	@ (341812e4 <run_cmsis+0x158>)
3418126c:	6813      	ldr	r3, [r2, #0]
3418126e:	f103 0301 	add.w	r3, r3, #1
34181272:	6013      	str	r3, [r2, #0]
34181274:	dd01      	ble.n	3418127a <run_cmsis+0xee>
34181276:	2b0f      	cmp	r3, #15
34181278:	dd99      	ble.n	341811ae <run_cmsis+0x22>
3418127a:	b003      	add	sp, #12
3418127c:	ecbd 8b04 	vpop	{d8-d9}
34181280:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181284:	ee07 3a90 	vmov	s15, r3
34181288:	eeb7 7a00 	vmov.f32	s14, #112	@ 0x3f800000  1.0
3418128c:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34181290:	ee87 0a27 	vdiv.f32	s0, s14, s15
34181294:	4628      	mov	r0, r5
34181296:	2220      	movs	r2, #32
34181298:	eeb3 0a40 	vcvtb.f16.f32	s0, s0
3418129c:	f856 1b04 	ldr.w	r1, [r6], #4
341812a0:	f007 fe82 	bl	34188fa8 <arm_scale_f16>
341812a4:	4628      	mov	r0, r5
341812a6:	2120      	movs	r1, #32
341812a8:	eeb0 0a68 	vmov.f32	s0, s17
341812ac:	f007 ff5c 	bl	34189168 <arm_fill_f16>
341812b0:	2300      	movs	r3, #0
341812b2:	6023      	str	r3, [r4, #0]
341812b4:	4b0a      	ldr	r3, [pc, #40]	@ (341812e0 <run_cmsis+0x154>)
341812b6:	3540      	adds	r5, #64	@ 0x40
341812b8:	429c      	cmp	r4, r3
341812ba:	d1ba      	bne.n	34181232 <run_cmsis+0xa6>
341812bc:	e7cb      	b.n	34181256 <run_cmsis+0xca>
341812be:	bf00      	nop
341812c0:	43200000 	.word	0x43200000
341812c4:	38d1b717 	.word	0x38d1b717
341812c8:	341cb914 	.word	0x341cb914
341812cc:	341cb690 	.word	0x341cb690
341812d0:	341ce114 	.word	0x341ce114
341812d4:	341ce39c 	.word	0x341ce39c
341812d8:	341ce114 	.word	0x341ce114
341812dc:	341ce374 	.word	0x341ce374
341812e0:	341ce398 	.word	0x341ce398
341812e4:	341cb68c 	.word	0x341cb68c
341812e8:	341ce378 	.word	0x341ce378

341812ec <tl_km_initialize_inputs_f16>:
341812ec:	f44f 5220 	mov.w	r2, #10240	@ 0x2800
341812f0:	b508      	push	{r3, lr}
341812f2:	4902      	ldr	r1, [pc, #8]	@ (341812fc <tl_km_initialize_inputs_f16+0x10>)
341812f4:	4802      	ldr	r0, [pc, #8]	@ (34181300 <tl_km_initialize_inputs_f16+0x14>)
341812f6:	f008 fe48 	bl	34189f8a <memcpy>
341812fa:	bd08      	pop	{r3, pc}
341812fc:	341c0000 	.word	0x341c0000
34181300:	341cb914 	.word	0x341cb914

34181304 <tl_km_init_f16>:
34181304:	4a27      	ldr	r2, [pc, #156]	@ (341813a4 <tl_km_init_f16+0xa0>)
34181306:	4b28      	ldr	r3, [pc, #160]	@ (341813a8 <tl_km_init_f16+0xa4>)
34181308:	4610      	mov	r0, r2
3418130a:	f103 0180 	add.w	r1, r3, #128	@ 0x80
3418130e:	b510      	push	{r4, lr}
34181310:	f103 0c40 	add.w	ip, r3, #64	@ 0x40
34181314:	f103 0ec0 	add.w	lr, r3, #192	@ 0xc0
34181318:	6091      	str	r1, [r2, #8]
3418131a:	f503 7180 	add.w	r1, r3, #256	@ 0x100
3418131e:	e9c2 e103 	strd	lr, r1, [r2, #12]
34181322:	e9c2 3c00 	strd	r3, ip, [r2]
34181326:	f503 71c0 	add.w	r1, r3, #384	@ 0x180
3418132a:	f503 7ca0 	add.w	ip, r3, #320	@ 0x140
3418132e:	e9c2 c105 	strd	ip, r1, [r2, #20]
34181332:	f503 7ee0 	add.w	lr, r3, #448	@ 0x1c0
34181336:	f503 7c00 	add.w	ip, r3, #512	@ 0x200
3418133a:	491c      	ldr	r1, [pc, #112]	@ (341813ac <tl_km_init_f16+0xa8>)
3418133c:	e9c2 ec07 	strd	lr, ip, [r2, #28]
34181340:	f102 0c20 	add.w	ip, r2, #32
34181344:	f04f 0e20 	mov.w	lr, #32
34181348:	f04e e001 	dls	lr, lr
3418134c:	f1a1 0240 	sub.w	r2, r1, #64	@ 0x40
34181350:	4614      	mov	r4, r2
34181352:	edd4 7900 	vldr.16	s15, [r4]
34181356:	461c      	mov	r4, r3
34181358:	3202      	adds	r2, #2
3418135a:	edc4 7900 	vstr.16	s15, [r4]
3418135e:	3302      	adds	r3, #2
34181360:	f00f c00b 	le	lr, 34181350 <tl_km_init_f16+0x4c>
34181364:	4584      	cmp	ip, r0
34181366:	f101 0140 	add.w	r1, r1, #64	@ 0x40
3418136a:	d002      	beq.n	34181372 <tl_km_init_f16+0x6e>
3418136c:	f850 3f04 	ldr.w	r3, [r0, #4]!
34181370:	e7e8      	b.n	34181344 <tl_km_init_f16+0x40>
34181372:	f44f 7220 	mov.w	r2, #640	@ 0x280
34181376:	21ff      	movs	r1, #255	@ 0xff
34181378:	480d      	ldr	r0, [pc, #52]	@ (341813b0 <tl_km_init_f16+0xac>)
3418137a:	f008 fd79 	bl	34189e70 <memset>
3418137e:	2224      	movs	r2, #36	@ 0x24
34181380:	2100      	movs	r1, #0
34181382:	480c      	ldr	r0, [pc, #48]	@ (341813b4 <tl_km_init_f16+0xb0>)
34181384:	f008 fd74 	bl	34189e70 <memset>
34181388:	f44f 7210 	mov.w	r2, #576	@ 0x240
3418138c:	2100      	movs	r1, #0
3418138e:	480a      	ldr	r0, [pc, #40]	@ (341813b8 <tl_km_init_f16+0xb4>)
34181390:	f008 fd6e 	bl	34189e70 <memset>
34181394:	f240 0000 	movw	r0, #0
34181398:	2200      	movs	r2, #0
3418139a:	4908      	ldr	r1, [pc, #32]	@ (341813bc <tl_km_init_f16+0xb8>)
3418139c:	4b08      	ldr	r3, [pc, #32]	@ (341813c0 <tl_km_init_f16+0xbc>)
3418139e:	8008      	strh	r0, [r1, #0]
341813a0:	601a      	str	r2, [r3, #0]
341813a2:	bd10      	pop	{r4, pc}
341813a4:	341ce114 	.word	0x341ce114
341813a8:	341ce138 	.word	0x341ce138
341813ac:	341cb954 	.word	0x341cb954
341813b0:	341cb694 	.word	0x341cb694
341813b4:	341ce378 	.word	0x341ce378
341813b8:	341ce39c 	.word	0x341ce39c
341813bc:	341cb690 	.word	0x341cb690
341813c0:	341cb68c 	.word	0x341cb68c

341813c4 <prepare>:
341813c4:	b508      	push	{r3, lr}
341813c6:	f7ff ff91 	bl	341812ec <tl_km_initialize_inputs_f16>
341813ca:	e8bd 4008 	ldmia.w	sp!, {r3, lr}
341813ce:	f7ff bf99 	b.w	34181304 <tl_km_init_f16>
341813d2:	bf00      	nop

341813d4 <tl_kmeans_f16>:
341813d4:	f240 0300 	movw	r3, #0
341813d8:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341813dc:	ed2d 8b10 	vpush	{d8-d15}
341813e0:	eea6 3b30 	vdup.16	q3, r3
341813e4:	b089      	sub	sp, #36	@ 0x24
341813e6:	ee09 3990 	vmov.f16	s19, r3
341813ea:	ed8d 7e80 	vstrh.16	q3, [sp, #0]
341813ee:	f8df 82ac 	ldr.w	r8, [pc, #684]	@ 3418169c <tl_kmeans_f16+0x2c8>
341813f2:	4ca5      	ldr	r4, [pc, #660]	@ (34181688 <tl_kmeans_f16+0x2b4>)
341813f4:	4da5      	ldr	r5, [pc, #660]	@ (3418168c <tl_kmeans_f16+0x2b8>)
341813f6:	4ea6      	ldr	r6, [pc, #664]	@ (34181690 <tl_kmeans_f16+0x2bc>)
341813f8:	eeb7 9900 	vmov.f16	s18, #112	@ 0x3f800000  1.0
341813fc:	edc5 9900 	vstr.16	s19, [r5]
34181400:	49a4      	ldr	r1, [pc, #656]	@ (34181694 <tl_kmeans_f16+0x2c0>)
34181402:	48a5      	ldr	r0, [pc, #660]	@ (34181698 <tl_kmeans_f16+0x2c4>)
34181404:	468c      	mov	ip, r1
34181406:	ecbc 7e88 	vldrh.u16	q3, [ip], #16
3418140a:	f8d8 2000 	ldr.w	r2, [r8]
3418140e:	ed91 fe90 	vldrh.u16	q7, [r1, #32]
34181412:	ed92 3e90 	vldrh.u16	q1, [r2, #32]
34181416:	ed92 5e98 	vldrh.u16	q2, [r2, #48]
3418141a:	ed91 de98 	vldrh.u16	q6, [r1, #48]
3418141e:	ed8d 7e88 	vstrh.16	q3, [sp, #16]
34181422:	ecb2 1e88 	vldrh.u16	q0, [r2], #16
34181426:	ef36 0d40 	vsub.f16	q0, q3, q0
3418142a:	ed9d 7e80 	vldrh.u16	q3, [sp, #0]
3418142e:	ed9c be80 	vldrh.u16	q5, [ip, #0]
34181432:	ef10 6c50 	vfma.f16	q3, q0, q0
34181436:	ed92 1e80 	vldrh.u16	q0, [r2, #0]
3418143a:	ef3a 0d40 	vsub.f16	q0, q5, q0
3418143e:	ef3e 2d42 	vsub.f16	q1, q7, q1
34181442:	ef10 6c50 	vfma.f16	q3, q0, q0
34181446:	ef3c 4d44 	vsub.f16	q2, q6, q2
3418144a:	ef12 6c52 	vfma.f16	q3, q1, q1
3418144e:	ef14 6c54 	vfma.f16	q3, q2, q2
34181452:	ee96 2b70 	vmov.u16	r2, d6[1]
34181456:	ee03 2990 	vmov.f16	s7, r2
3418145a:	eeb6 2b30 	vmov.u16	r2, d6[2]
3418145e:	ee04 2990 	vmov.f16	s9, r2
34181462:	eeb6 2b70 	vmov.u16	r2, d6[3]
34181466:	ee36 4923 	vadd.f16	s8, s12, s7
3418146a:	ee05 2910 	vmov.f16	s10, r2
3418146e:	ee97 2b30 	vmov.u16	r2, d7[0]
34181472:	eeb7 bb70 	vmov.u16	fp, d7[3]
34181476:	ee05 2990 	vmov.f16	s11, r2
3418147a:	ee97 cb70 	vmov.u16	ip, d7[1]
3418147e:	eeb7 2b30 	vmov.u16	r2, d7[2]
34181482:	ee74 7984 	vadd.f16	s15, s9, s8
34181486:	ee75 7927 	vadd.f16	s15, s10, s15
3418148a:	ee07 c910 	vmov.f16	s14, ip
3418148e:	ee75 79a7 	vadd.f16	s15, s11, s15
34181492:	ee77 7927 	vadd.f16	s15, s14, s15
34181496:	ee07 2910 	vmov.f16	s14, r2
3418149a:	ee08 b990 	vmov.f16	s17, fp
3418149e:	ee77 7927 	vadd.f16	s15, s14, s15
341814a2:	4f7e      	ldr	r7, [pc, #504]	@ (3418169c <tl_kmeans_f16+0x2c8>)
341814a4:	2300      	movs	r3, #0
341814a6:	46b8      	mov	r8, r7
341814a8:	46ba      	mov	sl, r7
341814aa:	f04f 0901 	mov.w	r9, #1
341814ae:	f04f 0e08 	mov.w	lr, #8
341814b2:	ee78 89a7 	vadd.f16	s17, s17, s15
341814b6:	f85a 2f04 	ldr.w	r2, [sl, #4]!
341814ba:	ed9d 7e88 	vldrh.u16	q3, [sp, #16]
341814be:	ed92 3e90 	vldrh.u16	q1, [r2, #32]
341814c2:	ed92 5e98 	vldrh.u16	q2, [r2, #48]
341814c6:	ecb2 1e88 	vldrh.u16	q0, [r2], #16
341814ca:	ef36 0d40 	vsub.f16	q0, q3, q0
341814ce:	ed9d 7e80 	vldrh.u16	q3, [sp, #0]
341814d2:	ef10 6c50 	vfma.f16	q3, q0, q0
341814d6:	ed92 1e80 	vldrh.u16	q0, [r2, #0]
341814da:	ef3a 0d40 	vsub.f16	q0, q5, q0
341814de:	ef3e 2d42 	vsub.f16	q1, q7, q1
341814e2:	ef10 6c50 	vfma.f16	q3, q0, q0
341814e6:	ef3c 4d44 	vsub.f16	q2, q6, q2
341814ea:	ef12 6c52 	vfma.f16	q3, q1, q1
341814ee:	ef14 6c54 	vfma.f16	q3, q2, q2
341814f2:	ee96 2b70 	vmov.u16	r2, d6[1]
341814f6:	eeb0 4a46 	vmov.f32	s8, s12
341814fa:	ee03 2990 	vmov.f16	s7, r2
341814fe:	eeb6 2b30 	vmov.u16	r2, d6[2]
34181502:	ee34 4923 	vadd.f16	s8, s8, s7
34181506:	ee04 2990 	vmov.f16	s9, r2
3418150a:	eeb6 2b70 	vmov.u16	r2, d6[3]
3418150e:	ee74 4984 	vadd.f16	s9, s9, s8
34181512:	ee05 2910 	vmov.f16	s10, r2
34181516:	ee97 2b30 	vmov.u16	r2, d7[0]
3418151a:	ee97 cb70 	vmov.u16	ip, d7[1]
3418151e:	ee05 2990 	vmov.f16	s11, r2
34181522:	ee35 5924 	vadd.f16	s10, s10, s9
34181526:	eeb7 2b30 	vmov.u16	r2, d7[2]
3418152a:	eeb7 bb70 	vmov.u16	fp, d7[3]
3418152e:	ee75 5985 	vadd.f16	s11, s11, s10
34181532:	ee07 c910 	vmov.f16	s14, ip
34181536:	ee06 2990 	vmov.f16	s13, r2
3418153a:	ee37 7925 	vadd.f16	s14, s14, s11
3418153e:	ee07 b990 	vmov.f16	s15, fp
34181542:	ee36 7987 	vadd.f16	s14, s13, s14
34181546:	ee77 7987 	vadd.f16	s15, s15, s14
3418154a:	eeb2 8a68 	vcvtb.f32.f16	s16, s17
3418154e:	eeb2 7a67 	vcvtb.f32.f16	s14, s15
34181552:	eeb4 7ac8 	vcmpe.f32	s14, s16
34181556:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418155a:	d502      	bpl.n	34181562 <tl_kmeans_f16+0x18e>
3418155c:	464b      	mov	r3, r9
3418155e:	eef0 8a67 	vmov.f32	s17, s15
34181562:	f1be 0e01 	subs.w	lr, lr, #1
34181566:	f109 0901 	add.w	r9, r9, #1
3418156a:	d1a4      	bne.n	341814b6 <tl_kmeans_f16+0xe2>
3418156c:	6842      	ldr	r2, [r0, #4]
3418156e:	429a      	cmp	r2, r3
34181570:	d005      	beq.n	3418157e <tl_kmeans_f16+0x1aa>
34181572:	edd5 7900 	vldr.16	s15, [r5]
34181576:	ee77 7989 	vadd.f16	s15, s15, s18
3418157a:	edc5 7900 	vstr.16	s15, [r5]
3418157e:	f04f 0e20 	mov.w	lr, #32
34181582:	f854 2023 	ldr.w	r2, [r4, r3, lsl #2]
34181586:	f04e e001 	dls	lr, lr
3418158a:	3201      	adds	r2, #1
3418158c:	f844 2023 	str.w	r2, [r4, r3, lsl #2]
34181590:	460a      	mov	r2, r1
34181592:	f8df a120 	ldr.w	sl, [pc, #288]	@ 341816b4 <tl_kmeans_f16+0x2e0>
34181596:	f840 3f04 	str.w	r3, [r0, #4]!
3418159a:	eb06 1383 	add.w	r3, r6, r3, lsl #6
3418159e:	4694      	mov	ip, r2
341815a0:	edd3 7900 	vldr.16	s15, [r3]
341815a4:	ed9c 7900 	vldr.16	s14, [ip]
341815a8:	469c      	mov	ip, r3
341815aa:	ee77 7987 	vadd.f16	s15, s15, s14
341815ae:	3202      	adds	r2, #2
341815b0:	edcc 7900 	vstr.16	s15, [ip]
341815b4:	3302      	adds	r3, #2
341815b6:	f00f c00f 	le	lr, 3418159e <tl_kmeans_f16+0x1ca>
341815ba:	4b39      	ldr	r3, [pc, #228]	@ (341816a0 <tl_kmeans_f16+0x2cc>)
341815bc:	3140      	adds	r1, #64	@ 0x40
341815be:	4299      	cmp	r1, r3
341815c0:	f47f af20 	bne.w	34181404 <tl_kmeans_f16+0x30>
341815c4:	4642      	mov	r2, r8
341815c6:	4b37      	ldr	r3, [pc, #220]	@ (341816a4 <tl_kmeans_f16+0x2d0>)
341815c8:	46b8      	mov	r8, r7
341815ca:	461f      	mov	r7, r3
341815cc:	4613      	mov	r3, r2
341815ce:	f1c6 0900 	rsb	r9, r6, #0
341815d2:	f857 2f04 	ldr.w	r2, [r7, #4]!
341815d6:	2a00      	cmp	r2, #0
341815d8:	dd4d      	ble.n	34181676 <tl_kmeans_f16+0x2a2>
341815da:	ee07 2a90 	vmov	s15, r2
341815de:	eeb8 7ae7 	vcvt.f32.s32	s14, s15
341815e2:	eb0a 0e09 	add.w	lr, sl, r9
341815e6:	f1ae 0e02 	sub.w	lr, lr, #2
341815ea:	ea4f 0e5e 	mov.w	lr, lr, lsr #1
341815ee:	f10e 0e01 	add.w	lr, lr, #1
341815f2:	f04e e001 	dls	lr, lr
341815f6:	eeb3 7a47 	vcvtb.f16.f32	s14, s14
341815fa:	f8d8 0000 	ldr.w	r0, [r8]
341815fe:	f1c9 0200 	rsb	r2, r9, #0
34181602:	4611      	mov	r1, r2
34181604:	edd1 7900 	vldr.16	s15, [r1]
34181608:	eec7 7987 	vdiv.f16	s15, s15, s14
3418160c:	3202      	adds	r2, #2
3418160e:	1881      	adds	r1, r0, r2
34181610:	4449      	add	r1, r9
34181612:	ed41 7901 	vstr.16	s15, [r1, #-2]
34181616:	ed42 9901 	vstr.16	s19, [r2, #-2]
3418161a:	f00f c00f 	le	lr, 34181602 <tl_kmeans_f16+0x22e>
3418161e:	2200      	movs	r2, #0
34181620:	603a      	str	r2, [r7, #0]
34181622:	4a21      	ldr	r2, [pc, #132]	@ (341816a8 <tl_kmeans_f16+0x2d4>)
34181624:	f108 0804 	add.w	r8, r8, #4
34181628:	4297      	cmp	r7, r2
3418162a:	f1a9 0940 	sub.w	r9, r9, #64	@ 0x40
3418162e:	f10a 0a40 	add.w	sl, sl, #64	@ 0x40
34181632:	d1ce      	bne.n	341815d2 <tl_kmeans_f16+0x1fe>
34181634:	f645 1200 	movw	r2, #22784	@ 0x5900
34181638:	edd5 7900 	vldr.16	s15, [r5]
3418163c:	ee07 2910 	vmov.f16	s14, r2
34181640:	eec7 7987 	vdiv.f16	s15, s15, s14
34181644:	eeb2 7a67 	vcvtb.f32.f16	s14, s15
34181648:	edc5 7900 	vstr.16	s15, [r5]
3418164c:	eddf 7a17 	vldr	s15, [pc, #92]	@ 341816ac <tl_kmeans_f16+0x2d8>
34181650:	eeb4 7ae7 	vcmpe.f32	s14, s15
34181654:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34181658:	4698      	mov	r8, r3
3418165a:	4b15      	ldr	r3, [pc, #84]	@ (341816b0 <tl_kmeans_f16+0x2dc>)
3418165c:	6818      	ldr	r0, [r3, #0]
3418165e:	f100 0001 	add.w	r0, r0, #1
34181662:	6018      	str	r0, [r3, #0]
34181664:	dd02      	ble.n	3418166c <tl_kmeans_f16+0x298>
34181666:	280f      	cmp	r0, #15
34181668:	f77f aec6 	ble.w	341813f8 <tl_kmeans_f16+0x24>
3418166c:	b009      	add	sp, #36	@ 0x24
3418166e:	ecbd 8b10 	vpop	{d8-d15}
34181672:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181676:	2240      	movs	r2, #64	@ 0x40
34181678:	2100      	movs	r1, #0
3418167a:	f1c9 0000 	rsb	r0, r9, #0
3418167e:	9304      	str	r3, [sp, #16]
34181680:	f008 fbf6 	bl	34189e70 <memset>
34181684:	9b04      	ldr	r3, [sp, #16]
34181686:	e7ca      	b.n	3418161e <tl_kmeans_f16+0x24a>
34181688:	341ce378 	.word	0x341ce378
3418168c:	341cb690 	.word	0x341cb690
34181690:	341ce39c 	.word	0x341ce39c
34181694:	341cb914 	.word	0x341cb914
34181698:	341cb690 	.word	0x341cb690
3418169c:	341ce114 	.word	0x341ce114
341816a0:	341ce114 	.word	0x341ce114
341816a4:	341ce374 	.word	0x341ce374
341816a8:	341ce398 	.word	0x341ce398
341816ac:	38d1c000 	.word	0x38d1c000
341816b0:	341cb68c 	.word	0x341cb68c
341816b4:	341ce3dc 	.word	0x341ce3dc

341816b8 <run_translib>:
341816b8:	f7ff be8c 	b.w	341813d4 <tl_kmeans_f16>

341816bc <out>:
341816bc:	4b02      	ldr	r3, [pc, #8]	@ (341816c8 <out+0xc>)
341816be:	eb03 0380 	add.w	r3, r3, r0, lsl #2
341816c2:	ed93 0a00 	vldr	s0, [r3]
341816c6:	4770      	bx	lr
341816c8:	341d3888 	.word	0x341d3888

341816cc <run_cmsis>:
341816cc:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341816d0:	ed2d 8b04 	vpush	{d8-d9}
341816d4:	eddf 8a47 	vldr	s17, [pc, #284]	@ 341817f4 <run_cmsis+0x128>
341816d8:	eddf 9a47 	vldr	s19, [pc, #284]	@ 341817f8 <run_cmsis+0x12c>
341816dc:	ed9f 9a47 	vldr	s18, [pc, #284]	@ 341817fc <run_cmsis+0x130>
341816e0:	f8df a124 	ldr.w	sl, [pc, #292]	@ 34181808 <run_cmsis+0x13c>
341816e4:	f8df 9138 	ldr.w	r9, [pc, #312]	@ 34181820 <run_cmsis+0x154>
341816e8:	b083      	sub	sp, #12
341816ea:	f04f 0b00 	mov.w	fp, #0
341816ee:	4e44      	ldr	r6, [pc, #272]	@ (34181800 <run_cmsis+0x134>)
341816f0:	4f44      	ldr	r7, [pc, #272]	@ (34181804 <run_cmsis+0x138>)
341816f2:	f8da 1000 	ldr.w	r1, [sl]
341816f6:	2220      	movs	r2, #32
341816f8:	4630      	mov	r0, r6
341816fa:	f007 fceb 	bl	341890d4 <arm_euclidean_distance_f32>
341816fe:	4b42      	ldr	r3, [pc, #264]	@ (34181808 <run_cmsis+0x13c>)
34181700:	2401      	movs	r4, #1
34181702:	461d      	mov	r5, r3
34181704:	f04f 0800 	mov.w	r8, #0
34181708:	469a      	mov	sl, r3
3418170a:	eeb0 8a40 	vmov.f32	s16, s0
3418170e:	9301      	str	r3, [sp, #4]
34181710:	2220      	movs	r2, #32
34181712:	4630      	mov	r0, r6
34181714:	f855 1f04 	ldr.w	r1, [r5, #4]!
34181718:	f007 fcdc 	bl	341890d4 <arm_euclidean_distance_f32>
3418171c:	eeb4 0ac8 	vcmpe.f32	s0, s16
34181720:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34181724:	bf48      	it	mi
34181726:	46a0      	movmi	r8, r4
34181728:	f104 0401 	add.w	r4, r4, #1
3418172c:	bf48      	it	mi
3418172e:	eeb0 8a40 	vmovmi.f32	s16, s0
34181732:	2c09      	cmp	r4, #9
34181734:	d1ec      	bne.n	34181710 <run_cmsis+0x44>
34181736:	687b      	ldr	r3, [r7, #4]
34181738:	4631      	mov	r1, r6
3418173a:	4543      	cmp	r3, r8
3418173c:	ea5b 9b0b 	cinc	fp, fp, ne
34181740:	f859 3028 	ldr.w	r3, [r9, r8, lsl #2]
34181744:	f847 8f04 	str.w	r8, [r7, #4]!
34181748:	3301      	adds	r3, #1
3418174a:	f849 3028 	str.w	r3, [r9, r8, lsl #2]
3418174e:	4b2f      	ldr	r3, [pc, #188]	@ (3418180c <run_cmsis+0x140>)
34181750:	3680      	adds	r6, #128	@ 0x80
34181752:	eb03 12c8 	add.w	r2, r3, r8, lsl #7
34181756:	4610      	mov	r0, r2
34181758:	2320      	movs	r3, #32
3418175a:	f007 fbfd 	bl	34188f58 <arm_add_f32>
3418175e:	4b2c      	ldr	r3, [pc, #176]	@ (34181810 <run_cmsis+0x144>)
34181760:	429e      	cmp	r6, r3
34181762:	d1c6      	bne.n	341816f2 <run_cmsis+0x26>
34181764:	4c2b      	ldr	r4, [pc, #172]	@ (34181814 <run_cmsis+0x148>)
34181766:	4d29      	ldr	r5, [pc, #164]	@ (3418180c <run_cmsis+0x140>)
34181768:	9e01      	ldr	r6, [sp, #4]
3418176a:	f854 3f04 	ldr.w	r3, [r4, #4]!
3418176e:	2b00      	cmp	r3, #0
34181770:	dc24      	bgt.n	341817bc <run_cmsis+0xf0>
34181772:	4628      	mov	r0, r5
34181774:	2120      	movs	r1, #32
34181776:	eeb0 0a68 	vmov.f32	s0, s17
3418177a:	f007 fd01 	bl	34189180 <arm_fill_f32>
3418177e:	2300      	movs	r3, #0
34181780:	6023      	str	r3, [r4, #0]
34181782:	4b25      	ldr	r3, [pc, #148]	@ (34181818 <run_cmsis+0x14c>)
34181784:	3580      	adds	r5, #128	@ 0x80
34181786:	429c      	cmp	r4, r3
34181788:	f106 0604 	add.w	r6, r6, #4
3418178c:	d1ed      	bne.n	3418176a <run_cmsis+0x9e>
3418178e:	ee07 ba90 	vmov	s15, fp
34181792:	eef8 7a67 	vcvt.f32.u32	s15, s15
34181796:	ee87 7aa9 	vdiv.f32	s14, s15, s19
3418179a:	eeb4 7ac9 	vcmpe.f32	s14, s18
3418179e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341817a2:	4a1e      	ldr	r2, [pc, #120]	@ (3418181c <run_cmsis+0x150>)
341817a4:	6813      	ldr	r3, [r2, #0]
341817a6:	f103 0301 	add.w	r3, r3, #1
341817aa:	6013      	str	r3, [r2, #0]
341817ac:	dd01      	ble.n	341817b2 <run_cmsis+0xe6>
341817ae:	2b0f      	cmp	r3, #15
341817b0:	dd9b      	ble.n	341816ea <run_cmsis+0x1e>
341817b2:	b003      	add	sp, #12
341817b4:	ecbd 8b04 	vpop	{d8-d9}
341817b8:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341817bc:	ee07 3a90 	vmov	s15, r3
341817c0:	eeb7 0a00 	vmov.f32	s0, #112	@ 0x3f800000  1.0
341817c4:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341817c8:	4628      	mov	r0, r5
341817ca:	ee80 0a27 	vdiv.f32	s0, s0, s15
341817ce:	2220      	movs	r2, #32
341817d0:	f856 1b04 	ldr.w	r1, [r6], #4
341817d4:	f007 fc0c 	bl	34188ff0 <arm_scale_f32>
341817d8:	4628      	mov	r0, r5
341817da:	2120      	movs	r1, #32
341817dc:	eeb0 0a68 	vmov.f32	s0, s17
341817e0:	f007 fcce 	bl	34189180 <arm_fill_f32>
341817e4:	2300      	movs	r3, #0
341817e6:	6023      	str	r3, [r4, #0]
341817e8:	4b0b      	ldr	r3, [pc, #44]	@ (34181818 <run_cmsis+0x14c>)
341817ea:	3580      	adds	r5, #128	@ 0x80
341817ec:	429c      	cmp	r4, r3
341817ee:	d1bc      	bne.n	3418176a <run_cmsis+0x9e>
341817f0:	e7cd      	b.n	3418178e <run_cmsis+0xc2>
341817f2:	bf00      	nop
341817f4:	00000000 	.word	0x00000000
341817f8:	43200000 	.word	0x43200000
341817fc:	38d1b717 	.word	0x38d1b717
34181800:	341ce864 	.word	0x341ce864
34181804:	341ce5e0 	.word	0x341ce5e0
34181808:	341d3864 	.word	0x341d3864
3418180c:	341d3d2c 	.word	0x341d3d2c
34181810:	341d3864 	.word	0x341d3864
34181814:	341d3d04 	.word	0x341d3d04
34181818:	341d3d28 	.word	0x341d3d28
3418181c:	341ce5dc 	.word	0x341ce5dc
34181820:	341d3d08 	.word	0x341d3d08

34181824 <tl_km_initialize_inputs_f32>:
34181824:	f44f 42a0 	mov.w	r2, #20480	@ 0x5000
34181828:	b508      	push	{r3, lr}
3418182a:	4902      	ldr	r1, [pc, #8]	@ (34181834 <tl_km_initialize_inputs_f32+0x10>)
3418182c:	4802      	ldr	r0, [pc, #8]	@ (34181838 <tl_km_initialize_inputs_f32+0x14>)
3418182e:	f008 fbac 	bl	34189f8a <memcpy>
34181832:	bd08      	pop	{r3, pc}
34181834:	341c2800 	.word	0x341c2800
34181838:	341ce864 	.word	0x341ce864

3418183c <tl_km_init_f32>:
3418183c:	4a25      	ldr	r2, [pc, #148]	@ (341818d4 <tl_km_init_f32+0x98>)
3418183e:	4b26      	ldr	r3, [pc, #152]	@ (341818d8 <tl_km_init_f32+0x9c>)
34181840:	4694      	mov	ip, r2
34181842:	f503 7180 	add.w	r1, r3, #256	@ 0x100
34181846:	b510      	push	{r4, lr}
34181848:	f103 0080 	add.w	r0, r3, #128	@ 0x80
3418184c:	f503 74c0 	add.w	r4, r3, #384	@ 0x180
34181850:	6091      	str	r1, [r2, #8]
34181852:	f503 7100 	add.w	r1, r3, #512	@ 0x200
34181856:	e9c2 4103 	strd	r4, r1, [r2, #12]
3418185a:	e9c2 3000 	strd	r3, r0, [r2]
3418185e:	f503 7140 	add.w	r1, r3, #768	@ 0x300
34181862:	f503 7020 	add.w	r0, r3, #640	@ 0x280
34181866:	e9c2 0105 	strd	r0, r1, [r2, #20]
3418186a:	f503 7460 	add.w	r4, r3, #896	@ 0x380
3418186e:	f503 6180 	add.w	r1, r3, #1024	@ 0x400
34181872:	481a      	ldr	r0, [pc, #104]	@ (341818dc <tl_km_init_f32+0xa0>)
34181874:	e9c2 4107 	strd	r4, r1, [r2, #28]
34181878:	f102 0420 	add.w	r4, r2, #32
3418187c:	f04f 0e20 	mov.w	lr, #32
34181880:	f04e e001 	dls	lr, lr
34181884:	f1a0 0280 	sub.w	r2, r0, #128	@ 0x80
34181888:	f852 1b04 	ldr.w	r1, [r2], #4
3418188c:	f843 1b04 	str.w	r1, [r3], #4
34181890:	f00f c007 	le	lr, 34181888 <tl_km_init_f32+0x4c>
34181894:	4564      	cmp	r4, ip
34181896:	f100 0080 	add.w	r0, r0, #128	@ 0x80
3418189a:	d002      	beq.n	341818a2 <tl_km_init_f32+0x66>
3418189c:	f85c 3f04 	ldr.w	r3, [ip, #4]!
341818a0:	e7ec      	b.n	3418187c <tl_km_init_f32+0x40>
341818a2:	f44f 7220 	mov.w	r2, #640	@ 0x280
341818a6:	21ff      	movs	r1, #255	@ 0xff
341818a8:	480d      	ldr	r0, [pc, #52]	@ (341818e0 <tl_km_init_f32+0xa4>)
341818aa:	f008 fae1 	bl	34189e70 <memset>
341818ae:	2224      	movs	r2, #36	@ 0x24
341818b0:	2100      	movs	r1, #0
341818b2:	480c      	ldr	r0, [pc, #48]	@ (341818e4 <tl_km_init_f32+0xa8>)
341818b4:	f008 fadc 	bl	34189e70 <memset>
341818b8:	f44f 6290 	mov.w	r2, #1152	@ 0x480
341818bc:	2100      	movs	r1, #0
341818be:	480a      	ldr	r0, [pc, #40]	@ (341818e8 <tl_km_init_f32+0xac>)
341818c0:	f008 fad6 	bl	34189e70 <memset>
341818c4:	2000      	movs	r0, #0
341818c6:	2200      	movs	r2, #0
341818c8:	4908      	ldr	r1, [pc, #32]	@ (341818ec <tl_km_init_f32+0xb0>)
341818ca:	4b09      	ldr	r3, [pc, #36]	@ (341818f0 <tl_km_init_f32+0xb4>)
341818cc:	6008      	str	r0, [r1, #0]
341818ce:	601a      	str	r2, [r3, #0]
341818d0:	bd10      	pop	{r4, pc}
341818d2:	bf00      	nop
341818d4:	341d3864 	.word	0x341d3864
341818d8:	341d3888 	.word	0x341d3888
341818dc:	341ce8e4 	.word	0x341ce8e4
341818e0:	341ce5e4 	.word	0x341ce5e4
341818e4:	341d3d08 	.word	0x341d3d08
341818e8:	341d3d2c 	.word	0x341d3d2c
341818ec:	341ce5e0 	.word	0x341ce5e0
341818f0:	341ce5dc 	.word	0x341ce5dc

341818f4 <prepare>:
341818f4:	b508      	push	{r3, lr}
341818f6:	f7ff ff95 	bl	34181824 <tl_km_initialize_inputs_f32>
341818fa:	e8bd 4008 	ldmia.w	sp!, {r3, lr}
341818fe:	f7ff bf9d 	b.w	3418183c <tl_km_init_f32>
34181902:	bf00      	nop

34181904 <tl_kmeans_f32>:
34181904:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181908:	4bf9      	ldr	r3, [pc, #996]	@ (34181cf0 <tl_kmeans_f32+0x3ec>)
3418190a:	ed2d 8b10 	vpush	{d8-d15}
3418190e:	681c      	ldr	r4, [r3, #0]
34181910:	4bf8      	ldr	r3, [pc, #992]	@ (34181cf4 <tl_kmeans_f32+0x3f0>)
34181912:	4ef9      	ldr	r6, [pc, #996]	@ (34181cf8 <tl_kmeans_f32+0x3f4>)
34181914:	681a      	ldr	r2, [r3, #0]
34181916:	4ff9      	ldr	r7, [pc, #996]	@ (34181cfc <tl_kmeans_f32+0x3f8>)
34181918:	4611      	mov	r1, r2
3418191a:	f8df 93f0 	ldr.w	r9, [pc, #1008]	@ 34181d0c <tl_kmeans_f32+0x408>
3418191e:	f8df 83f0 	ldr.w	r8, [pc, #1008]	@ 34181d10 <tl_kmeans_f32+0x40c>
34181922:	b091      	sub	sp, #68	@ 0x44
34181924:	eddf 7af6 	vldr	s15, [pc, #984]	@ 34181d00 <tl_kmeans_f32+0x3fc>
34181928:	edc7 7a00 	vstr	s15, [r7]
3418192c:	4df5      	ldr	r5, [pc, #980]	@ (34181d04 <tl_kmeans_f32+0x400>)
3418192e:	4bf6      	ldr	r3, [pc, #984]	@ (34181d08 <tl_kmeans_f32+0x404>)
34181930:	edd5 7a0c 	vldr	s15, [r5, #48]	@ 0x30
34181934:	ed95 8a0d 	vldr	s16, [r5, #52]	@ 0x34
34181938:	ed94 1a0d 	vldr	s2, [r4, #52]	@ 0x34
3418193c:	edd4 0a0c 	vldr	s1, [r4, #48]	@ 0x30
34181940:	edd5 1a00 	vldr	s3, [r5]
34181944:	ee77 0ae0 	vsub.f32	s1, s15, s1
34181948:	edd4 da00 	vldr	s27, [r4]
3418194c:	edcd 7a05 	vstr	s15, [sp, #20]
34181950:	ee78 7a41 	vsub.f32	s15, s16, s2
34181954:	ed95 2a01 	vldr	s4, [r5, #4]
34181958:	ed94 da01 	vldr	s26, [r4, #4]
3418195c:	ee71 daed 	vsub.f32	s27, s3, s27
34181960:	edcd 7a0e 	vstr	s15, [sp, #56]	@ 0x38
34181964:	eddf 7ae6 	vldr	s15, [pc, #920]	@ 34181d00 <tl_kmeans_f32+0x3fc>
34181968:	edd5 2a02 	vldr	s5, [r5, #8]
3418196c:	edd4 ca02 	vldr	s25, [r4, #8]
34181970:	ee32 da4d 	vsub.f32	s26, s4, s26
34181974:	eeed 7aad 	vfma.f32	s15, s27, s27
34181978:	ed95 3a03 	vldr	s6, [r5, #12]
3418197c:	ed94 ca03 	vldr	s24, [r4, #12]
34181980:	ee72 caec 	vsub.f32	s25, s5, s25
34181984:	eeed 7a0d 	vfma.f32	s15, s26, s26
34181988:	edd5 3a04 	vldr	s7, [r5, #16]
3418198c:	edd4 ba04 	vldr	s23, [r4, #16]
34181990:	ee33 ca4c 	vsub.f32	s24, s6, s24
34181994:	eeec 7aac 	vfma.f32	s15, s25, s25
34181998:	ed95 4a05 	vldr	s8, [r5, #20]
3418199c:	ed94 ba05 	vldr	s22, [r4, #20]
341819a0:	ee73 baeb 	vsub.f32	s23, s7, s23
341819a4:	eeec 7a0c 	vfma.f32	s15, s24, s24
341819a8:	ed8d 8a06 	vstr	s16, [sp, #24]
341819ac:	ed95 8a0e 	vldr	s16, [r5, #56]	@ 0x38
341819b0:	edd5 4a06 	vldr	s9, [r5, #24]
341819b4:	edd4 aa06 	vldr	s21, [r4, #24]
341819b8:	ee34 ba4b 	vsub.f32	s22, s8, s22
341819bc:	eeeb 7aab 	vfma.f32	s15, s23, s23
341819c0:	ed95 5a07 	vldr	s10, [r5, #28]
341819c4:	ed94 aa07 	vldr	s20, [r4, #28]
341819c8:	edd5 5a08 	vldr	s11, [r5, #32]
341819cc:	edd4 9a08 	vldr	s19, [r4, #32]
341819d0:	ed95 6a09 	vldr	s12, [r5, #36]	@ 0x24
341819d4:	ed94 9a09 	vldr	s18, [r4, #36]	@ 0x24
341819d8:	edd5 6a0a 	vldr	s13, [r5, #40]	@ 0x28
341819dc:	edd4 8a0a 	vldr	s17, [r4, #40]	@ 0x28
341819e0:	ed95 7a0b 	vldr	s14, [r5, #44]	@ 0x2c
341819e4:	ed94 0a0b 	vldr	s0, [r4, #44]	@ 0x2c
341819e8:	ed8d 8a07 	vstr	s16, [sp, #28]
341819ec:	edd5 da0f 	vldr	s27, [r5, #60]	@ 0x3c
341819f0:	ee74 aaea 	vsub.f32	s21, s9, s21
341819f4:	edd4 fa0e 	vldr	s31, [r4, #56]	@ 0x38
341819f8:	eeeb 7a0b 	vfma.f32	s15, s22, s22
341819fc:	edcd da00 	vstr	s27, [sp]
34181a00:	ed95 ea10 	vldr	s28, [r5, #64]	@ 0x40
34181a04:	ee78 fa6f 	vsub.f32	s31, s16, s31
34181a08:	ee35 aa4a 	vsub.f32	s20, s10, s20
34181a0c:	ed9d 8a00 	vldr	s16, [sp]
34181a10:	ed94 fa0f 	vldr	s30, [r4, #60]	@ 0x3c
34181a14:	eeea 7aaa 	vfma.f32	s15, s21, s21
34181a18:	ed8d ea01 	vstr	s28, [sp, #4]
34181a1c:	edd5 da11 	vldr	s27, [r5, #68]	@ 0x44
34181a20:	ee38 fa4f 	vsub.f32	s30, s16, s30
34181a24:	ee75 9ae9 	vsub.f32	s19, s11, s19
34181a28:	ed9d 8a01 	vldr	s16, [sp, #4]
34181a2c:	edd4 ea10 	vldr	s29, [r4, #64]	@ 0x40
34181a30:	eeea 7a0a 	vfma.f32	s15, s20, s20
34181a34:	edcd da02 	vstr	s27, [sp, #8]
34181a38:	edd5 da12 	vldr	s27, [r5, #72]	@ 0x48
34181a3c:	ee78 ea6e 	vsub.f32	s29, s16, s29
34181a40:	ee36 9a49 	vsub.f32	s18, s12, s18
34181a44:	ed9d 8a02 	vldr	s16, [sp, #8]
34181a48:	ed94 ea11 	vldr	s28, [r4, #68]	@ 0x44
34181a4c:	eee9 7aa9 	vfma.f32	s15, s19, s19
34181a50:	edcd da03 	vstr	s27, [sp, #12]
34181a54:	ee38 ea4e 	vsub.f32	s28, s16, s28
34181a58:	ee76 8ae8 	vsub.f32	s17, s13, s17
34181a5c:	ed9d 8a03 	vldr	s16, [sp, #12]
34181a60:	edd4 da12 	vldr	s27, [r4, #72]	@ 0x48
34181a64:	eee9 7a09 	vfma.f32	s15, s18, s18
34181a68:	ed95 1a13 	vldr	s2, [r5, #76]	@ 0x4c
34181a6c:	ee37 0a40 	vsub.f32	s0, s14, s0
34181a70:	ee78 da6d 	vsub.f32	s27, s16, s27
34181a74:	eee8 7aa8 	vfma.f32	s15, s17, s17
34181a78:	ed94 8a13 	vldr	s16, [r4, #76]	@ 0x4c
34181a7c:	edd5 ba16 	vldr	s23, [r5, #88]	@ 0x58
34181a80:	ee31 da48 	vsub.f32	s26, s2, s16
34181a84:	ed95 ca17 	vldr	s24, [r5, #92]	@ 0x5c
34181a88:	ed95 8a15 	vldr	s16, [r5, #84]	@ 0x54
34181a8c:	ed8d 1a08 	vstr	s2, [sp, #32]
34181a90:	eee0 7a00 	vfma.f32	s15, s0, s0
34181a94:	ed95 1a14 	vldr	s2, [r5, #80]	@ 0x50
34181a98:	ed94 0a15 	vldr	s0, [r4, #84]	@ 0x54
34181a9c:	ed94 aa17 	vldr	s20, [r4, #92]	@ 0x5c
34181aa0:	eee0 7aa0 	vfma.f32	s15, s1, s1
34181aa4:	ed8d 1a09 	vstr	s2, [sp, #36]	@ 0x24
34181aa8:	edd4 0a14 	vldr	s1, [r4, #80]	@ 0x50
34181aac:	ed8d 8a0a 	vstr	s16, [sp, #40]	@ 0x28
34181ab0:	edcd ba0b 	vstr	s23, [sp, #44]	@ 0x2c
34181ab4:	edd4 8a16 	vldr	s17, [r4, #88]	@ 0x58
34181ab8:	ed8d ca0c 	vstr	s24, [sp, #48]	@ 0x30
34181abc:	edd5 ca18 	vldr	s25, [r5, #96]	@ 0x60
34181ac0:	ed95 9a19 	vldr	s18, [r5, #100]	@ 0x64
34181ac4:	ed8d 9a04 	vstr	s18, [sp, #16]
34181ac8:	ed9d 9a0e 	vldr	s18, [sp, #56]	@ 0x38
34181acc:	eee9 7a09 	vfma.f32	s15, s18, s18
34181ad0:	eeef 7aaf 	vfma.f32	s15, s31, s31
34181ad4:	eeef 7a0f 	vfma.f32	s15, s30, s30
34181ad8:	eeee 7aae 	vfma.f32	s15, s29, s29
34181adc:	eeee 7a0e 	vfma.f32	s15, s28, s28
34181ae0:	eeed 7aad 	vfma.f32	s15, s27, s27
34181ae4:	ee71 9a60 	vsub.f32	s19, s2, s1
34181ae8:	eeed 7a0d 	vfma.f32	s15, s26, s26
34181aec:	ee38 9a40 	vsub.f32	s18, s16, s0
34181af0:	eee9 7aa9 	vfma.f32	s15, s19, s19
34181af4:	ee7b 8ae8 	vsub.f32	s17, s23, s17
34181af8:	eee9 7a09 	vfma.f32	s15, s18, s18
34181afc:	ee3c 0a4a 	vsub.f32	s0, s24, s20
34181b00:	edd4 aa18 	vldr	s21, [r4, #96]	@ 0x60
34181b04:	eee8 7aa8 	vfma.f32	s15, s17, s17
34181b08:	ee7c 0aea 	vsub.f32	s1, s25, s21
34181b0c:	ed94 ba19 	vldr	s22, [r4, #100]	@ 0x64
34181b10:	eee0 7a00 	vfma.f32	s15, s0, s0
34181b14:	ed9d 1a04 	vldr	s2, [sp, #16]
34181b18:	eee0 7aa0 	vfma.f32	s15, s1, s1
34181b1c:	ee31 1a4b 	vsub.f32	s2, s2, s22
34181b20:	edd4 0a1a 	vldr	s1, [r4, #104]	@ 0x68
34181b24:	ed95 ea1a 	vldr	s28, [r5, #104]	@ 0x68
34181b28:	ed94 0a1b 	vldr	s0, [r4, #108]	@ 0x6c
34181b2c:	eee1 7a01 	vfma.f32	s15, s2, s2
34181b30:	ee7e 9a60 	vsub.f32	s19, s28, s1
34181b34:	edd5 ea1b 	vldr	s29, [r5, #108]	@ 0x6c
34181b38:	edd4 8a1c 	vldr	s17, [r4, #112]	@ 0x70
34181b3c:	ee3e 9ac0 	vsub.f32	s18, s29, s0
34181b40:	ed95 fa1c 	vldr	s30, [r5, #112]	@ 0x70
34181b44:	eee9 7aa9 	vfma.f32	s15, s19, s19
34181b48:	ee3f 1a68 	vsub.f32	s2, s30, s17
34181b4c:	edd5 fa1d 	vldr	s31, [r5, #116]	@ 0x74
34181b50:	ed94 aa1d 	vldr	s20, [r4, #116]	@ 0x74
34181b54:	eee9 7a09 	vfma.f32	s15, s18, s18
34181b58:	ed95 8a1e 	vldr	s16, [r5, #120]	@ 0x78
34181b5c:	eee1 7a01 	vfma.f32	s15, s2, s2
34181b60:	edd4 aa1e 	vldr	s21, [r4, #120]	@ 0x78
34181b64:	ee7f 8aca 	vsub.f32	s17, s31, s20
34181b68:	edd5 ba1f 	vldr	s23, [r5, #124]	@ 0x7c
34181b6c:	ed94 ba1f 	vldr	s22, [r4, #124]	@ 0x7c
34181b70:	ee38 0a6a 	vsub.f32	s0, s16, s21
34181b74:	eee8 7aa8 	vfma.f32	s15, s17, s17
34181b78:	ee7b 0acb 	vsub.f32	s1, s23, s22
34181b7c:	eee0 7a00 	vfma.f32	s15, s0, s0
34181b80:	eee0 7aa0 	vfma.f32	s15, s1, s1
34181b84:	485a      	ldr	r0, [pc, #360]	@ (34181cf0 <tl_kmeans_f32+0x3ec>)
34181b86:	f04f 0c00 	mov.w	ip, #0
34181b8a:	4683      	mov	fp, r0
34181b8c:	f04f 0a01 	mov.w	sl, #1
34181b90:	edcd ca0d 	vstr	s25, [sp, #52]	@ 0x34
34181b94:	ed8d 8a0e 	vstr	s16, [sp, #56]	@ 0x38
34181b98:	edcd ba0f 	vstr	s23, [sp, #60]	@ 0x3c
34181b9c:	eeb0 1a67 	vmov.f32	s2, s15
34181ba0:	f04f 0e08 	mov.w	lr, #8
34181ba4:	f85b 2f04 	ldr.w	r2, [fp, #4]!
34181ba8:	ed9d da05 	vldr	s26, [sp, #20]
34181bac:	edd2 7a0c 	vldr	s15, [r2, #48]	@ 0x30
34181bb0:	edd2 da00 	vldr	s27, [r2]
34181bb4:	ee3d da67 	vsub.f32	s26, s26, s15
34181bb8:	edd2 ca01 	vldr	s25, [r2, #4]
34181bbc:	ee71 daed 	vsub.f32	s27, s3, s27
34181bc0:	eddf 7a4f 	vldr	s15, [pc, #316]	@ 34181d00 <tl_kmeans_f32+0x3fc>
34181bc4:	ed92 ca02 	vldr	s24, [r2, #8]
34181bc8:	ee72 ca6c 	vsub.f32	s25, s4, s25
34181bcc:	eeed 7aad 	vfma.f32	s15, s27, s27
34181bd0:	edd2 ba03 	vldr	s23, [r2, #12]
34181bd4:	ee32 cacc 	vsub.f32	s24, s5, s24
34181bd8:	eeec 7aac 	vfma.f32	s15, s25, s25
34181bdc:	ed92 ba04 	vldr	s22, [r2, #16]
34181be0:	ee73 ba6b 	vsub.f32	s23, s6, s23
34181be4:	eeec 7a0c 	vfma.f32	s15, s24, s24
34181be8:	edd2 aa05 	vldr	s21, [r2, #20]
34181bec:	ee33 bacb 	vsub.f32	s22, s7, s22
34181bf0:	eeeb 7aab 	vfma.f32	s15, s23, s23
34181bf4:	ed92 aa06 	vldr	s20, [r2, #24]
34181bf8:	ee74 aa6a 	vsub.f32	s21, s8, s21
34181bfc:	eeeb 7a0b 	vfma.f32	s15, s22, s22
34181c00:	edd2 9a07 	vldr	s19, [r2, #28]
34181c04:	ee34 aaca 	vsub.f32	s20, s9, s20
34181c08:	eeea 7aaa 	vfma.f32	s15, s21, s21
34181c0c:	ed92 9a08 	vldr	s18, [r2, #32]
34181c10:	ee75 9a69 	vsub.f32	s19, s10, s19
34181c14:	eeea 7a0a 	vfma.f32	s15, s20, s20
34181c18:	edd2 8a09 	vldr	s17, [r2, #36]	@ 0x24
34181c1c:	ee35 9ac9 	vsub.f32	s18, s11, s18
34181c20:	eee9 7aa9 	vfma.f32	s15, s19, s19
34181c24:	ed92 0a0a 	vldr	s0, [r2, #40]	@ 0x28
34181c28:	ee76 8a68 	vsub.f32	s17, s12, s17
34181c2c:	eee9 7a09 	vfma.f32	s15, s18, s18
34181c30:	edd2 0a0b 	vldr	s1, [r2, #44]	@ 0x2c
34181c34:	ee36 0ac0 	vsub.f32	s0, s13, s0
34181c38:	eee8 7aa8 	vfma.f32	s15, s17, s17
34181c3c:	ee77 0a60 	vsub.f32	s1, s14, s1
34181c40:	eee0 7a00 	vfma.f32	s15, s0, s0
34181c44:	ed9d 8a06 	vldr	s16, [sp, #24]
34181c48:	eee0 7aa0 	vfma.f32	s15, s1, s1
34181c4c:	edd2 0a0d 	vldr	s1, [r2, #52]	@ 0x34
34181c50:	eeed 7a0d 	vfma.f32	s15, s26, s26
34181c54:	ee78 0a60 	vsub.f32	s1, s16, s1
34181c58:	edd2 da0e 	vldr	s27, [r2, #56]	@ 0x38
34181c5c:	ed9d 8a07 	vldr	s16, [sp, #28]
34181c60:	ed92 da0f 	vldr	s26, [r2, #60]	@ 0x3c
34181c64:	ee78 da6d 	vsub.f32	s27, s16, s27
34181c68:	eee0 7aa0 	vfma.f32	s15, s1, s1
34181c6c:	ed9d 8a00 	vldr	s16, [sp]
34181c70:	edd2 ca10 	vldr	s25, [r2, #64]	@ 0x40
34181c74:	ee38 da4d 	vsub.f32	s26, s16, s26
34181c78:	eeed 7aad 	vfma.f32	s15, s27, s27
34181c7c:	ed9d 8a01 	vldr	s16, [sp, #4]
34181c80:	ed92 ca11 	vldr	s24, [r2, #68]	@ 0x44
34181c84:	edd2 ba12 	vldr	s23, [r2, #72]	@ 0x48
34181c88:	ed92 ba13 	vldr	s22, [r2, #76]	@ 0x4c
34181c8c:	edd2 aa14 	vldr	s21, [r2, #80]	@ 0x50
34181c90:	ed92 aa15 	vldr	s20, [r2, #84]	@ 0x54
34181c94:	edd2 9a16 	vldr	s19, [r2, #88]	@ 0x58
34181c98:	ed92 9a17 	vldr	s18, [r2, #92]	@ 0x5c
34181c9c:	edd2 8a18 	vldr	s17, [r2, #96]	@ 0x60
34181ca0:	ed92 0a19 	vldr	s0, [r2, #100]	@ 0x64
34181ca4:	ee78 ca6c 	vsub.f32	s25, s16, s25
34181ca8:	eeed 7a0d 	vfma.f32	s15, s26, s26
34181cac:	ed9d 8a02 	vldr	s16, [sp, #8]
34181cb0:	eeec 7aac 	vfma.f32	s15, s25, s25
34181cb4:	ee38 ca4c 	vsub.f32	s24, s16, s24
34181cb8:	ed9d 8a03 	vldr	s16, [sp, #12]
34181cbc:	eeec 7a0c 	vfma.f32	s15, s24, s24
34181cc0:	ee78 ba6b 	vsub.f32	s23, s16, s23
34181cc4:	ed9d 8a08 	vldr	s16, [sp, #32]
34181cc8:	eeeb 7aab 	vfma.f32	s15, s23, s23
34181ccc:	ee38 ba4b 	vsub.f32	s22, s16, s22
34181cd0:	ed9d 8a09 	vldr	s16, [sp, #36]	@ 0x24
34181cd4:	eeeb 7a0b 	vfma.f32	s15, s22, s22
34181cd8:	ee78 aa6a 	vsub.f32	s21, s16, s21
34181cdc:	ed9d 8a0a 	vldr	s16, [sp, #40]	@ 0x28
34181ce0:	eeea 7aaa 	vfma.f32	s15, s21, s21
34181ce4:	ee38 aa4a 	vsub.f32	s20, s16, s20
34181ce8:	ed9d 8a0b 	vldr	s16, [sp, #44]	@ 0x2c
34181cec:	e012      	b.n	34181d14 <tl_kmeans_f32+0x410>
34181cee:	bf00      	nop
34181cf0:	341d3864 	.word	0x341d3864
34181cf4:	341ce5dc 	.word	0x341ce5dc
34181cf8:	341d3d08 	.word	0x341d3d08
34181cfc:	341ce5e0 	.word	0x341ce5e0
34181d00:	00000000 	.word	0x00000000
34181d04:	341ce864 	.word	0x341ce864
34181d08:	341ce5e0 	.word	0x341ce5e0
34181d0c:	341d3864 	.word	0x341d3864
34181d10:	341d3d2c 	.word	0x341d3d2c
34181d14:	eeea 7a0a 	vfma.f32	s15, s20, s20
34181d18:	ee78 9a69 	vsub.f32	s19, s16, s19
34181d1c:	ed9d 8a0c 	vldr	s16, [sp, #48]	@ 0x30
34181d20:	eee9 7aa9 	vfma.f32	s15, s19, s19
34181d24:	ee38 9a49 	vsub.f32	s18, s16, s18
34181d28:	ed9d 8a0d 	vldr	s16, [sp, #52]	@ 0x34
34181d2c:	eee9 7a09 	vfma.f32	s15, s18, s18
34181d30:	ee78 8a68 	vsub.f32	s17, s16, s17
34181d34:	ed9d 8a04 	vldr	s16, [sp, #16]
34181d38:	eee8 7aa8 	vfma.f32	s15, s17, s17
34181d3c:	ee38 0a40 	vsub.f32	s0, s16, s0
34181d40:	ed92 aa1a 	vldr	s20, [r2, #104]	@ 0x68
34181d44:	eee0 7a00 	vfma.f32	s15, s0, s0
34181d48:	edd2 9a1b 	vldr	s19, [r2, #108]	@ 0x6c
34181d4c:	ee3e aa4a 	vsub.f32	s20, s28, s20
34181d50:	ed92 9a1c 	vldr	s18, [r2, #112]	@ 0x70
34181d54:	ee7e 9ae9 	vsub.f32	s19, s29, s19
34181d58:	eeea 7a0a 	vfma.f32	s15, s20, s20
34181d5c:	edd2 8a1d 	vldr	s17, [r2, #116]	@ 0x74
34181d60:	ee3f 9a49 	vsub.f32	s18, s30, s18
34181d64:	eee9 7aa9 	vfma.f32	s15, s19, s19
34181d68:	ed9d 8a0e 	vldr	s16, [sp, #56]	@ 0x38
34181d6c:	ed92 0a1e 	vldr	s0, [r2, #120]	@ 0x78
34181d70:	ee7f 8ae8 	vsub.f32	s17, s31, s17
34181d74:	eee9 7a09 	vfma.f32	s15, s18, s18
34181d78:	ee38 0a40 	vsub.f32	s0, s16, s0
34181d7c:	edd2 0a1f 	vldr	s1, [r2, #124]	@ 0x7c
34181d80:	ed9d 8a0f 	vldr	s16, [sp, #60]	@ 0x3c
34181d84:	eee8 7aa8 	vfma.f32	s15, s17, s17
34181d88:	ee78 0a60 	vsub.f32	s1, s16, s1
34181d8c:	eee0 7a00 	vfma.f32	s15, s0, s0
34181d90:	eee0 7aa0 	vfma.f32	s15, s1, s1
34181d94:	eeb4 1ae7 	vcmpe.f32	s2, s15
34181d98:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34181d9c:	bfc4      	itt	gt
34181d9e:	46d4      	movgt	ip, sl
34181da0:	eeb0 1a67 	vmovgt.f32	s2, s15
34181da4:	f1be 0e01 	subs.w	lr, lr, #1
34181da8:	f10a 0a01 	add.w	sl, sl, #1
34181dac:	f47f aefa 	bne.w	34181ba4 <tl_kmeans_f32+0x2a0>
34181db0:	685a      	ldr	r2, [r3, #4]
34181db2:	4562      	cmp	r2, ip
34181db4:	d007      	beq.n	34181dc6 <tl_kmeans_f32+0x4c2>
34181db6:	edd7 7a00 	vldr	s15, [r7]
34181dba:	eeb7 7a00 	vmov.f32	s14, #112	@ 0x3f800000  1.0
34181dbe:	ee77 7a87 	vadd.f32	s15, s15, s14
34181dc2:	edc7 7a00 	vstr	s15, [r7]
34181dc6:	f04f 0e20 	mov.w	lr, #32
34181dca:	f856 202c 	ldr.w	r2, [r6, ip, lsl #2]
34181dce:	f843 cf04 	str.w	ip, [r3, #4]!
34181dd2:	3201      	adds	r2, #1
34181dd4:	f846 202c 	str.w	r2, [r6, ip, lsl #2]
34181dd8:	f04e e001 	dls	lr, lr
34181ddc:	eb08 12cc 	add.w	r2, r8, ip, lsl #7
34181de0:	46ac      	mov	ip, r5
34181de2:	f8df b0e8 	ldr.w	fp, [pc, #232]	@ 34181ecc <tl_kmeans_f32+0x5c8>
34181de6:	edd2 7a00 	vldr	s15, [r2]
34181dea:	ecbc 7a01 	vldmia	ip!, {s14}
34181dee:	ee77 7a87 	vadd.f32	s15, s15, s14
34181df2:	ece2 7a01 	vstmia	r2!, {s15}
34181df6:	f00f c00b 	le	lr, 34181de6 <tl_kmeans_f32+0x4e2>
34181dfa:	3580      	adds	r5, #128	@ 0x80
34181dfc:	45a9      	cmp	r9, r5
34181dfe:	f47f ad97 	bne.w	34181930 <tl_kmeans_f32+0x2c>
34181e02:	9400      	str	r4, [sp, #0]
34181e04:	460b      	mov	r3, r1
34181e06:	4604      	mov	r4, r0
34181e08:	f8df a0c4 	ldr.w	sl, [pc, #196]	@ 34181ed0 <tl_kmeans_f32+0x5cc>
34181e0c:	f1c8 0500 	rsb	r5, r8, #0
34181e10:	f85a 2f04 	ldr.w	r2, [sl, #4]!
34181e14:	2a00      	cmp	r2, #0
34181e16:	dd46      	ble.n	34181ea6 <tl_kmeans_f32+0x5a2>
34181e18:	ee07 2a90 	vmov	s15, r2
34181e1c:	eb0b 0e05 	add.w	lr, fp, r5
34181e20:	f1ae 0e04 	sub.w	lr, lr, #4
34181e24:	ea4f 0e9e 	mov.w	lr, lr, lsr #2
34181e28:	f10e 0e01 	add.w	lr, lr, #1
34181e2c:	eef8 6ae7 	vcvt.f32.s32	s13, s15
34181e30:	f04e e001 	dls	lr, lr
34181e34:	6820      	ldr	r0, [r4, #0]
34181e36:	426a      	negs	r2, r5
34181e38:	ecb2 7a01 	vldmia	r2!, {s14}
34181e3c:	eec7 7a26 	vdiv.f32	s15, s14, s13
34181e40:	1881      	adds	r1, r0, r2
34181e42:	4429      	add	r1, r5
34181e44:	ed41 7a01 	vstr	s15, [r1, #-4]
34181e48:	eddf 7a1b 	vldr	s15, [pc, #108]	@ 34181eb8 <tl_kmeans_f32+0x5b4>
34181e4c:	ed42 7a01 	vstr	s15, [r2, #-4]
34181e50:	f00f c00f 	le	lr, 34181e38 <tl_kmeans_f32+0x534>
34181e54:	2200      	movs	r2, #0
34181e56:	f8ca 2000 	str.w	r2, [sl]
34181e5a:	4a18      	ldr	r2, [pc, #96]	@ (34181ebc <tl_kmeans_f32+0x5b8>)
34181e5c:	3404      	adds	r4, #4
34181e5e:	4552      	cmp	r2, sl
34181e60:	f1a5 0580 	sub.w	r5, r5, #128	@ 0x80
34181e64:	f10b 0b80 	add.w	fp, fp, #128	@ 0x80
34181e68:	d1d2      	bne.n	34181e10 <tl_kmeans_f32+0x50c>
34181e6a:	ed97 7a00 	vldr	s14, [r7]
34181e6e:	eddf 7a14 	vldr	s15, [pc, #80]	@ 34181ec0 <tl_kmeans_f32+0x5bc>
34181e72:	eec7 7a27 	vdiv.f32	s15, s14, s15
34181e76:	ed9f 7a13 	vldr	s14, [pc, #76]	@ 34181ec4 <tl_kmeans_f32+0x5c0>
34181e7a:	eef4 7ac7 	vcmpe.f32	s15, s14
34181e7e:	4619      	mov	r1, r3
34181e80:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34181e84:	edc7 7a00 	vstr	s15, [r7]
34181e88:	9c00      	ldr	r4, [sp, #0]
34181e8a:	f101 0101 	add.w	r1, r1, #1
34181e8e:	dd02      	ble.n	34181e96 <tl_kmeans_f32+0x592>
34181e90:	290f      	cmp	r1, #15
34181e92:	f77f ad47 	ble.w	34181924 <tl_kmeans_f32+0x20>
34181e96:	4608      	mov	r0, r1
34181e98:	4b0b      	ldr	r3, [pc, #44]	@ (34181ec8 <tl_kmeans_f32+0x5c4>)
34181e9a:	6019      	str	r1, [r3, #0]
34181e9c:	b011      	add	sp, #68	@ 0x44
34181e9e:	ecbd 8b10 	vpop	{d8-d15}
34181ea2:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181ea6:	2280      	movs	r2, #128	@ 0x80
34181ea8:	2100      	movs	r1, #0
34181eaa:	4268      	negs	r0, r5
34181eac:	9301      	str	r3, [sp, #4]
34181eae:	f007 ffdf 	bl	34189e70 <memset>
34181eb2:	9b01      	ldr	r3, [sp, #4]
34181eb4:	e7ce      	b.n	34181e54 <tl_kmeans_f32+0x550>
34181eb6:	bf00      	nop
34181eb8:	00000000 	.word	0x00000000
34181ebc:	341d3d28 	.word	0x341d3d28
34181ec0:	43200000 	.word	0x43200000
34181ec4:	38d1b717 	.word	0x38d1b717
34181ec8:	341ce5dc 	.word	0x341ce5dc
34181ecc:	341d3dac 	.word	0x341d3dac
34181ed0:	341d3d04 	.word	0x341d3d04

34181ed4 <run_translib>:
34181ed4:	f7ff bd16 	b.w	34181904 <tl_kmeans_f32>

34181ed8 <HAL_InitTick>:
34181ed8:	b538      	push	{r3, r4, r5, lr}
34181eda:	4b0f      	ldr	r3, [pc, #60]	@ (34181f18 <HAL_InitTick+0x40>)
34181edc:	781b      	ldrb	r3, [r3, #0]
34181ede:	b90b      	cbnz	r3, 34181ee4 <HAL_InitTick+0xc>
34181ee0:	2001      	movs	r0, #1
34181ee2:	bd38      	pop	{r3, r4, r5, pc}
34181ee4:	f44f 727a 	mov.w	r2, #1000	@ 0x3e8
34181ee8:	fbb2 f3f3 	udiv	r3, r2, r3
34181eec:	490b      	ldr	r1, [pc, #44]	@ (34181f1c <HAL_InitTick+0x44>)
34181eee:	4605      	mov	r5, r0
34181ef0:	6808      	ldr	r0, [r1, #0]
34181ef2:	fbb0 f0f3 	udiv	r0, r0, r3
34181ef6:	f000 f885 	bl	34182004 <HAL_SYSTICK_Config>
34181efa:	4604      	mov	r4, r0
34181efc:	2800      	cmp	r0, #0
34181efe:	d1ef      	bne.n	34181ee0 <HAL_InitTick+0x8>
34181f00:	2d0f      	cmp	r5, #15
34181f02:	d8ed      	bhi.n	34181ee0 <HAL_InitTick+0x8>
34181f04:	4602      	mov	r2, r0
34181f06:	4629      	mov	r1, r5
34181f08:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34181f0c:	f000 f840 	bl	34181f90 <HAL_NVIC_SetPriority>
34181f10:	4b03      	ldr	r3, [pc, #12]	@ (34181f20 <HAL_InitTick+0x48>)
34181f12:	4620      	mov	r0, r4
34181f14:	601d      	str	r5, [r3, #0]
34181f16:	bd38      	pop	{r3, r4, r5, pc}
34181f18:	341c7800 	.word	0x341c7800
34181f1c:	341c7808 	.word	0x341c7808
34181f20:	341c7804 	.word	0x341c7804

34181f24 <HAL_Init>:
34181f24:	2003      	movs	r0, #3
34181f26:	b510      	push	{r4, lr}
34181f28:	f000 f820 	bl	34181f6c <HAL_NVIC_SetPriorityGrouping>
34181f2c:	f006 fdd2 	bl	34188ad4 <SystemCoreClockUpdate>
34181f30:	200f      	movs	r0, #15
34181f32:	f7ff ffd1 	bl	34181ed8 <HAL_InitTick>
34181f36:	b110      	cbz	r0, 34181f3e <HAL_Init+0x1a>
34181f38:	2401      	movs	r4, #1
34181f3a:	4620      	mov	r0, r4
34181f3c:	bd10      	pop	{r4, pc}
34181f3e:	4604      	mov	r4, r0
34181f40:	f006 fc4c 	bl	341887dc <HAL_MspInit>
34181f44:	4620      	mov	r0, r4
34181f46:	bd10      	pop	{r4, pc}

34181f48 <HAL_IncTick>:
34181f48:	4a03      	ldr	r2, [pc, #12]	@ (34181f58 <HAL_IncTick+0x10>)
34181f4a:	4b04      	ldr	r3, [pc, #16]	@ (34181f5c <HAL_IncTick+0x14>)
34181f4c:	6811      	ldr	r1, [r2, #0]
34181f4e:	781b      	ldrb	r3, [r3, #0]
34181f50:	440b      	add	r3, r1
34181f52:	6013      	str	r3, [r2, #0]
34181f54:	4770      	bx	lr
34181f56:	bf00      	nop
34181f58:	341d41ac 	.word	0x341d41ac
34181f5c:	341c7800 	.word	0x341c7800

34181f60 <HAL_GetTick>:
34181f60:	4b01      	ldr	r3, [pc, #4]	@ (34181f68 <HAL_GetTick+0x8>)
34181f62:	6818      	ldr	r0, [r3, #0]
34181f64:	4770      	bx	lr
34181f66:	bf00      	nop
34181f68:	341d41ac 	.word	0x341d41ac

34181f6c <HAL_NVIC_SetPriorityGrouping>:
34181f6c:	f64f 0cff 	movw	ip, #63743	@ 0xf8ff
34181f70:	4906      	ldr	r1, [pc, #24]	@ (34181f8c <HAL_NVIC_SetPriorityGrouping+0x20>)
34181f72:	0203      	lsls	r3, r0, #8
34181f74:	68ca      	ldr	r2, [r1, #12]
34181f76:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34181f7a:	ea02 020c 	and.w	r2, r2, ip
34181f7e:	4313      	orrs	r3, r2
34181f80:	f043 63bf 	orr.w	r3, r3, #100139008	@ 0x5f80000
34181f84:	f443 3300 	orr.w	r3, r3, #131072	@ 0x20000
34181f88:	60cb      	str	r3, [r1, #12]
34181f8a:	4770      	bx	lr
34181f8c:	e000ed00 	.word	0xe000ed00

34181f90 <HAL_NVIC_SetPriority>:
34181f90:	4b1a      	ldr	r3, [pc, #104]	@ (34181ffc <HAL_NVIC_SetPriority+0x6c>)
34181f92:	b510      	push	{r4, lr}
34181f94:	68db      	ldr	r3, [r3, #12]
34181f96:	f3c3 2302 	ubfx	r3, r3, #8, #3
34181f9a:	f1c3 0e07 	rsb	lr, r3, #7
34181f9e:	f1be 0f04 	cmp.w	lr, #4
34181fa2:	f103 0404 	add.w	r4, r3, #4
34181fa6:	bf28      	it	cs
34181fa8:	f04f 0e04 	movcs.w	lr, #4
34181fac:	2c06      	cmp	r4, #6
34181fae:	d91b      	bls.n	34181fe8 <HAL_NVIC_SetPriority+0x58>
34181fb0:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
34181fb4:	f1a3 0c03 	sub.w	ip, r3, #3
34181fb8:	fa04 f30c 	lsl.w	r3, r4, ip
34181fbc:	ea22 0203 	bic.w	r2, r2, r3
34181fc0:	f04f 33ff 	mov.w	r3, #4294967295	@ 0xffffffff
34181fc4:	fa03 f30e 	lsl.w	r3, r3, lr
34181fc8:	ea21 0303 	bic.w	r3, r1, r3
34181fcc:	fa03 f30c 	lsl.w	r3, r3, ip
34181fd0:	4313      	orrs	r3, r2
34181fd2:	011b      	lsls	r3, r3, #4
34181fd4:	2800      	cmp	r0, #0
34181fd6:	b2db      	uxtb	r3, r3
34181fd8:	db09      	blt.n	34181fee <HAL_NVIC_SetPriority+0x5e>
34181fda:	f100 4060 	add.w	r0, r0, #3758096384	@ 0xe0000000
34181fde:	f500 4061 	add.w	r0, r0, #57600	@ 0xe100
34181fe2:	f880 3300 	strb.w	r3, [r0, #768]	@ 0x300
34181fe6:	bd10      	pop	{r4, pc}
34181fe8:	2200      	movs	r2, #0
34181fea:	4694      	mov	ip, r2
34181fec:	e7e8      	b.n	34181fc0 <HAL_NVIC_SetPriority+0x30>
34181fee:	4a04      	ldr	r2, [pc, #16]	@ (34182000 <HAL_NVIC_SetPriority+0x70>)
34181ff0:	f000 000f 	and.w	r0, r0, #15
34181ff4:	4402      	add	r2, r0
34181ff6:	7613      	strb	r3, [r2, #24]
34181ff8:	bd10      	pop	{r4, pc}
34181ffa:	bf00      	nop
34181ffc:	e000ed00 	.word	0xe000ed00
34182000:	e000ecfc 	.word	0xe000ecfc

34182004 <HAL_SYSTICK_Config>:
34182004:	3801      	subs	r0, #1
34182006:	f1b0 7f80 	cmp.w	r0, #16777216	@ 0x1000000
3418200a:	d301      	bcc.n	34182010 <HAL_SYSTICK_Config+0xc>
3418200c:	2001      	movs	r0, #1
3418200e:	4770      	bx	lr
34182010:	f04f 23e0 	mov.w	r3, #3758153728	@ 0xe000e000
34182014:	f04f 0cf0 	mov.w	ip, #240	@ 0xf0
34182018:	2200      	movs	r2, #0
3418201a:	2107      	movs	r1, #7
3418201c:	b410      	push	{r4}
3418201e:	4c05      	ldr	r4, [pc, #20]	@ (34182034 <HAL_SYSTICK_Config+0x30>)
34182020:	6158      	str	r0, [r3, #20]
34182022:	f884 c023 	strb.w	ip, [r4, #35]	@ 0x23
34182026:	4610      	mov	r0, r2
34182028:	619a      	str	r2, [r3, #24]
3418202a:	f85d 4b04 	ldr.w	r4, [sp], #4
3418202e:	6119      	str	r1, [r3, #16]
34182030:	4770      	bx	lr
34182032:	bf00      	nop
34182034:	e000ed00 	.word	0xe000ed00

34182038 <HAL_GPIO_Init>:
34182038:	680b      	ldr	r3, [r1, #0]
3418203a:	2b00      	cmp	r3, #0
3418203c:	f000 81d1 	beq.w	341823e2 <HAL_GPIO_Init+0x3aa>
34182040:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34182044:	4a81      	ldr	r2, [pc, #516]	@ (3418224c <HAL_GPIO_Init+0x214>)
34182046:	b083      	sub	sp, #12
34182048:	4290      	cmp	r0, r2
3418204a:	f04f 0200 	mov.w	r2, #0
3418204e:	f000 80f9 	beq.w	34182244 <HAL_GPIO_Init+0x20c>
34182052:	f04f 0b01 	mov.w	fp, #1
34182056:	f8df 8200 	ldr.w	r8, [pc, #512]	@ 34182258 <HAL_GPIO_Init+0x220>
3418205a:	9100      	str	r1, [sp, #0]
3418205c:	fa0b fc02 	lsl.w	ip, fp, r2
34182060:	ea1c 0903 	ands.w	r9, ip, r3
34182064:	f000 80a3 	beq.w	341821ae <HAL_GPIO_Init+0x176>
34182068:	9900      	ldr	r1, [sp, #0]
3418206a:	0054      	lsls	r4, r2, #1
3418206c:	684d      	ldr	r5, [r1, #4]
3418206e:	2103      	movs	r1, #3
34182070:	f005 0703 	and.w	r7, r5, #3
34182074:	fa01 f604 	lsl.w	r6, r1, r4
34182078:	f107 3eff 	add.w	lr, r7, #4294967295	@ 0xffffffff
3418207c:	9900      	ldr	r1, [sp, #0]
3418207e:	f1be 0f01 	cmp.w	lr, #1
34182082:	ea6f 0606 	mvn.w	r6, r6
34182086:	f8d1 a008 	ldr.w	sl, [r1, #8]
3418208a:	f240 8098 	bls.w	341821be <HAL_GPIO_Init+0x186>
3418208e:	2f03      	cmp	r7, #3
34182090:	d102      	bne.n	34182098 <HAL_GPIO_Init+0x60>
34182092:	f1ba 0f01 	cmp.w	sl, #1
34182096:	d009      	beq.n	341820ac <HAL_GPIO_Init+0x74>
34182098:	f8d0 c00c 	ldr.w	ip, [r0, #12]
3418209c:	fa0a fa04 	lsl.w	sl, sl, r4
341820a0:	ea0c 0c06 	and.w	ip, ip, r6
341820a4:	ea4a 0a0c 	orr.w	sl, sl, ip
341820a8:	f8c0 a00c 	str.w	sl, [r0, #12]
341820ac:	fa07 f404 	lsl.w	r4, r7, r4
341820b0:	6807      	ldr	r7, [r0, #0]
341820b2:	f415 3f40 	tst.w	r5, #196608	@ 0x30000
341820b6:	ea06 0607 	and.w	r6, r6, r7
341820ba:	ea44 0406 	orr.w	r4, r4, r6
341820be:	6004      	str	r4, [r0, #0]
341820c0:	d075      	beq.n	341821ae <HAL_GPIO_Init+0x176>
341820c2:	210f      	movs	r1, #15
341820c4:	f022 0403 	bic.w	r4, r2, #3
341820c8:	f002 0703 	and.w	r7, r2, #3
341820cc:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
341820d0:	00ff      	lsls	r7, r7, #3
341820d2:	fa01 fc07 	lsl.w	ip, r1, r7
341820d6:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
341820da:	495d      	ldr	r1, [pc, #372]	@ (34182250 <HAL_GPIO_Init+0x218>)
341820dc:	6e26      	ldr	r6, [r4, #96]	@ 0x60
341820de:	4288      	cmp	r0, r1
341820e0:	ea26 060c 	bic.w	r6, r6, ip
341820e4:	f000 80a8 	beq.w	34182238 <HAL_GPIO_Init+0x200>
341820e8:	495a      	ldr	r1, [pc, #360]	@ (34182254 <HAL_GPIO_Init+0x21c>)
341820ea:	4288      	cmp	r0, r1
341820ec:	d033      	beq.n	34182156 <HAL_GPIO_Init+0x11e>
341820ee:	f8df c16c 	ldr.w	ip, [pc, #364]	@ 3418225c <HAL_GPIO_Init+0x224>
341820f2:	4560      	cmp	r0, ip
341820f4:	f000 816f 	beq.w	341823d6 <HAL_GPIO_Init+0x39e>
341820f8:	f8df c164 	ldr.w	ip, [pc, #356]	@ 34182260 <HAL_GPIO_Init+0x228>
341820fc:	4560      	cmp	r0, ip
341820fe:	f000 8171 	beq.w	341823e4 <HAL_GPIO_Init+0x3ac>
34182102:	f8df c160 	ldr.w	ip, [pc, #352]	@ 34182264 <HAL_GPIO_Init+0x22c>
34182106:	4560      	cmp	r0, ip
34182108:	f000 815f 	beq.w	341823ca <HAL_GPIO_Init+0x392>
3418210c:	f8df c158 	ldr.w	ip, [pc, #344]	@ 34182268 <HAL_GPIO_Init+0x230>
34182110:	4560      	cmp	r0, ip
34182112:	f000 8173 	beq.w	341823fc <HAL_GPIO_Init+0x3c4>
34182116:	f8df c154 	ldr.w	ip, [pc, #340]	@ 3418226c <HAL_GPIO_Init+0x234>
3418211a:	4560      	cmp	r0, ip
3418211c:	f000 8174 	beq.w	34182408 <HAL_GPIO_Init+0x3d0>
34182120:	f8df c14c 	ldr.w	ip, [pc, #332]	@ 34182270 <HAL_GPIO_Init+0x238>
34182124:	4560      	cmp	r0, ip
34182126:	f000 8175 	beq.w	34182414 <HAL_GPIO_Init+0x3dc>
3418212a:	f8df c148 	ldr.w	ip, [pc, #328]	@ 34182274 <HAL_GPIO_Init+0x23c>
3418212e:	4560      	cmp	r0, ip
34182130:	f000 815e 	beq.w	341823f0 <HAL_GPIO_Init+0x3b8>
34182134:	f8df c140 	ldr.w	ip, [pc, #320]	@ 34182278 <HAL_GPIO_Init+0x240>
34182138:	4560      	cmp	r0, ip
3418213a:	f000 8171 	beq.w	34182420 <HAL_GPIO_Init+0x3e8>
3418213e:	f8df c13c 	ldr.w	ip, [pc, #316]	@ 3418227c <HAL_GPIO_Init+0x244>
34182142:	4560      	cmp	r0, ip
34182144:	bf0c      	ite	eq
34182146:	f04f 0c0b 	moveq.w	ip, #11
3418214a:	f04f 0c10 	movne.w	ip, #16
3418214e:	fa0c f707 	lsl.w	r7, ip, r7
34182152:	433e      	orrs	r6, r7
34182154:	e004      	b.n	34182160 <HAL_GPIO_Init+0x128>
34182156:	f04f 0c02 	mov.w	ip, #2
3418215a:	fa0c f707 	lsl.w	r7, ip, r7
3418215e:	433e      	orrs	r6, r7
34182160:	6626      	str	r6, [r4, #96]	@ 0x60
34182162:	ea6f 0609 	mvn.w	r6, r9
34182166:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
3418216a:	03ef      	lsls	r7, r5, #15
3418216c:	bf54      	ite	pl
3418216e:	4034      	andpl	r4, r6
34182170:	ea49 0404 	orrmi.w	r4, r9, r4
34182174:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
34182178:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
3418217c:	03a9      	lsls	r1, r5, #14
3418217e:	bf54      	ite	pl
34182180:	4034      	andpl	r4, r6
34182182:	ea49 0404 	orrmi.w	r4, r9, r4
34182186:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
3418218a:	f8d8 4000 	ldr.w	r4, [r8]
3418218e:	02ef      	lsls	r7, r5, #11
34182190:	bf54      	ite	pl
34182192:	4034      	andpl	r4, r6
34182194:	ea49 0404 	orrmi.w	r4, r9, r4
34182198:	f8c8 4000 	str.w	r4, [r8]
3418219c:	f8d8 4004 	ldr.w	r4, [r8, #4]
341821a0:	02a9      	lsls	r1, r5, #10
341821a2:	bf54      	ite	pl
341821a4:	4034      	andpl	r4, r6
341821a6:	ea49 0404 	orrmi.w	r4, r9, r4
341821aa:	f8c8 4004 	str.w	r4, [r8, #4]
341821ae:	3201      	adds	r2, #1
341821b0:	fa33 f402 	lsrs.w	r4, r3, r2
341821b4:	f47f af52 	bne.w	3418205c <HAL_GPIO_Init+0x24>
341821b8:	b003      	add	sp, #12
341821ba:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341821be:	f8d0 e008 	ldr.w	lr, [r0, #8]
341821c2:	68c9      	ldr	r1, [r1, #12]
341821c4:	ea0e 0e06 	and.w	lr, lr, r6
341821c8:	40a1      	lsls	r1, r4
341821ca:	ea41 0e0e 	orr.w	lr, r1, lr
341821ce:	f8c0 e008 	str.w	lr, [r0, #8]
341821d2:	f8d0 e004 	ldr.w	lr, [r0, #4]
341821d6:	fa0a fa04 	lsl.w	sl, sl, r4
341821da:	ea2e 0e0c 	bic.w	lr, lr, ip
341821de:	f3c5 1c00 	ubfx	ip, r5, #4, #1
341821e2:	fa0c fc02 	lsl.w	ip, ip, r2
341821e6:	ea4c 0c0e 	orr.w	ip, ip, lr
341821ea:	f8c0 c004 	str.w	ip, [r0, #4]
341821ee:	f8d0 c00c 	ldr.w	ip, [r0, #12]
341821f2:	2f02      	cmp	r7, #2
341821f4:	ea0c 0c06 	and.w	ip, ip, r6
341821f8:	ea4a 0a0c 	orr.w	sl, sl, ip
341821fc:	f8c0 a00c 	str.w	sl, [r0, #12]
34182200:	f47f af54 	bne.w	341820ac <HAL_GPIO_Init+0x74>
34182204:	ea4f 0ed2 	mov.w	lr, r2, lsr #3
34182208:	eb00 0e8e 	add.w	lr, r0, lr, lsl #2
3418220c:	f8de 1020 	ldr.w	r1, [lr, #32]
34182210:	f002 0c07 	and.w	ip, r2, #7
34182214:	9101      	str	r1, [sp, #4]
34182216:	9900      	ldr	r1, [sp, #0]
34182218:	ea4f 0c8c 	mov.w	ip, ip, lsl #2
3418221c:	6909      	ldr	r1, [r1, #16]
3418221e:	fa01 fa0c 	lsl.w	sl, r1, ip
34182222:	210f      	movs	r1, #15
34182224:	fa01 fc0c 	lsl.w	ip, r1, ip
34182228:	9901      	ldr	r1, [sp, #4]
3418222a:	ea21 0c0c 	bic.w	ip, r1, ip
3418222e:	ea4a 0a0c 	orr.w	sl, sl, ip
34182232:	f8ce a020 	str.w	sl, [lr, #32]
34182236:	e739      	b.n	341820ac <HAL_GPIO_Init+0x74>
34182238:	f04f 0c01 	mov.w	ip, #1
3418223c:	fa0c f707 	lsl.w	r7, ip, r7
34182240:	433e      	orrs	r6, r7
34182242:	e78d      	b.n	34182160 <HAL_GPIO_Init+0x128>
34182244:	f8df 8010 	ldr.w	r8, [pc, #16]	@ 34182258 <HAL_GPIO_Init+0x220>
34182248:	e062      	b.n	34182310 <HAL_GPIO_Init+0x2d8>
3418224a:	bf00      	nop
3418224c:	56020000 	.word	0x56020000
34182250:	56020400 	.word	0x56020400
34182254:	56020800 	.word	0x56020800
34182258:	56025000 	.word	0x56025000
3418225c:	56020c00 	.word	0x56020c00
34182260:	56021000 	.word	0x56021000
34182264:	56021400 	.word	0x56021400
34182268:	56021800 	.word	0x56021800
3418226c:	56021c00 	.word	0x56021c00
34182270:	56023400 	.word	0x56023400
34182274:	56023800 	.word	0x56023800
34182278:	56023c00 	.word	0x56023c00
3418227c:	56024000 	.word	0x56024000
34182280:	2c03      	cmp	r4, #3
34182282:	d101      	bne.n	34182288 <HAL_GPIO_Init+0x250>
34182284:	2e01      	cmp	r6, #1
34182286:	d006      	beq.n	34182296 <HAL_GPIO_Init+0x25e>
34182288:	68c5      	ldr	r5, [r0, #12]
3418228a:	fa06 f60e 	lsl.w	r6, r6, lr
3418228e:	ea0c 0505 	and.w	r5, ip, r5
34182292:	432e      	orrs	r6, r5
34182294:	60c6      	str	r6, [r0, #12]
34182296:	6805      	ldr	r5, [r0, #0]
34182298:	fa04 f40e 	lsl.w	r4, r4, lr
3418229c:	ea05 050c 	and.w	r5, r5, ip
341822a0:	432c      	orrs	r4, r5
341822a2:	f417 3f40 	tst.w	r7, #196608	@ 0x30000
341822a6:	6004      	str	r4, [r0, #0]
341822a8:	d02d      	beq.n	34182306 <HAL_GPIO_Init+0x2ce>
341822aa:	260f      	movs	r6, #15
341822ac:	f022 0403 	bic.w	r4, r2, #3
341822b0:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
341822b4:	f002 0503 	and.w	r5, r2, #3
341822b8:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
341822bc:	00ed      	lsls	r5, r5, #3
341822be:	fa06 f505 	lsl.w	r5, r6, r5
341822c2:	6e26      	ldr	r6, [r4, #96]	@ 0x60
341822c4:	ea26 0505 	bic.w	r5, r6, r5
341822c8:	6625      	str	r5, [r4, #96]	@ 0x60
341822ca:	03fe      	lsls	r6, r7, #15
341822cc:	ea6f 0509 	mvn.w	r5, r9
341822d0:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
341822d4:	d476      	bmi.n	341823c4 <HAL_GPIO_Init+0x38c>
341822d6:	402c      	ands	r4, r5
341822d8:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
341822dc:	03be      	lsls	r6, r7, #14
341822de:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
341822e2:	d46c      	bmi.n	341823be <HAL_GPIO_Init+0x386>
341822e4:	402c      	ands	r4, r5
341822e6:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
341822ea:	02fe      	lsls	r6, r7, #11
341822ec:	f8d8 4000 	ldr.w	r4, [r8]
341822f0:	d462      	bmi.n	341823b8 <HAL_GPIO_Init+0x380>
341822f2:	402c      	ands	r4, r5
341822f4:	f8c8 4000 	str.w	r4, [r8]
341822f8:	02be      	lsls	r6, r7, #10
341822fa:	f8d8 4004 	ldr.w	r4, [r8, #4]
341822fe:	d458      	bmi.n	341823b2 <HAL_GPIO_Init+0x37a>
34182300:	402c      	ands	r4, r5
34182302:	f8c8 4004 	str.w	r4, [r8, #4]
34182306:	3201      	adds	r2, #1
34182308:	fa33 f402 	lsrs.w	r4, r3, r2
3418230c:	f43f af54 	beq.w	341821b8 <HAL_GPIO_Init+0x180>
34182310:	2401      	movs	r4, #1
34182312:	fa04 f502 	lsl.w	r5, r4, r2
34182316:	ea13 0905 	ands.w	r9, r3, r5
3418231a:	d0f4      	beq.n	34182306 <HAL_GPIO_Init+0x2ce>
3418231c:	2603      	movs	r6, #3
3418231e:	684f      	ldr	r7, [r1, #4]
34182320:	fa02 fe04 	lsl.w	lr, r2, r4
34182324:	f007 0403 	and.w	r4, r7, #3
34182328:	f104 3aff 	add.w	sl, r4, #4294967295	@ 0xffffffff
3418232c:	fa06 fc0e 	lsl.w	ip, r6, lr
34182330:	f1ba 0f01 	cmp.w	sl, #1
34182334:	ea6f 0c0c 	mvn.w	ip, ip
34182338:	688e      	ldr	r6, [r1, #8]
3418233a:	d8a1      	bhi.n	34182280 <HAL_GPIO_Init+0x248>
3418233c:	fa06 f60e 	lsl.w	r6, r6, lr
34182340:	f8d0 b008 	ldr.w	fp, [r0, #8]
34182344:	9600      	str	r6, [sp, #0]
34182346:	68ce      	ldr	r6, [r1, #12]
34182348:	ea0c 0b0b 	and.w	fp, ip, fp
3418234c:	fa06 fa0e 	lsl.w	sl, r6, lr
34182350:	ea4a 0a0b 	orr.w	sl, sl, fp
34182354:	f8c0 a008 	str.w	sl, [r0, #8]
34182358:	f8d0 a004 	ldr.w	sl, [r0, #4]
3418235c:	9e00      	ldr	r6, [sp, #0]
3418235e:	ea2a 0a05 	bic.w	sl, sl, r5
34182362:	f3c7 1500 	ubfx	r5, r7, #4, #1
34182366:	4095      	lsls	r5, r2
34182368:	ea45 050a 	orr.w	r5, r5, sl
3418236c:	6045      	str	r5, [r0, #4]
3418236e:	68c5      	ldr	r5, [r0, #12]
34182370:	2c02      	cmp	r4, #2
34182372:	ea0c 0505 	and.w	r5, ip, r5
34182376:	ea46 0605 	orr.w	r6, r6, r5
3418237a:	60c6      	str	r6, [r0, #12]
3418237c:	d18b      	bne.n	34182296 <HAL_GPIO_Init+0x25e>
3418237e:	690d      	ldr	r5, [r1, #16]
34182380:	f002 0a07 	and.w	sl, r2, #7
34182384:	ea4f 0a8a 	mov.w	sl, sl, lsl #2
34182388:	fa05 f50a 	lsl.w	r5, r5, sl
3418238c:	9500      	str	r5, [sp, #0]
3418238e:	250f      	movs	r5, #15
34182390:	08d6      	lsrs	r6, r2, #3
34182392:	00b6      	lsls	r6, r6, #2
34182394:	f106 46ac 	add.w	r6, r6, #1442840576	@ 0x56000000
34182398:	f506 3600 	add.w	r6, r6, #131072	@ 0x20000
3418239c:	f8d6 b020 	ldr.w	fp, [r6, #32]
341823a0:	fa05 fa0a 	lsl.w	sl, r5, sl
341823a4:	9d00      	ldr	r5, [sp, #0]
341823a6:	ea2b 0b0a 	bic.w	fp, fp, sl
341823aa:	ea45 050b 	orr.w	r5, r5, fp
341823ae:	6235      	str	r5, [r6, #32]
341823b0:	e771      	b.n	34182296 <HAL_GPIO_Init+0x25e>
341823b2:	ea49 0404 	orr.w	r4, r9, r4
341823b6:	e7a4      	b.n	34182302 <HAL_GPIO_Init+0x2ca>
341823b8:	ea44 0409 	orr.w	r4, r4, r9
341823bc:	e79a      	b.n	341822f4 <HAL_GPIO_Init+0x2bc>
341823be:	ea44 0409 	orr.w	r4, r4, r9
341823c2:	e790      	b.n	341822e6 <HAL_GPIO_Init+0x2ae>
341823c4:	ea44 0409 	orr.w	r4, r4, r9
341823c8:	e786      	b.n	341822d8 <HAL_GPIO_Init+0x2a0>
341823ca:	f04f 0c05 	mov.w	ip, #5
341823ce:	fa0c f707 	lsl.w	r7, ip, r7
341823d2:	433e      	orrs	r6, r7
341823d4:	e6c4      	b.n	34182160 <HAL_GPIO_Init+0x128>
341823d6:	f04f 0c03 	mov.w	ip, #3
341823da:	fa0c f707 	lsl.w	r7, ip, r7
341823de:	433e      	orrs	r6, r7
341823e0:	e6be      	b.n	34182160 <HAL_GPIO_Init+0x128>
341823e2:	4770      	bx	lr
341823e4:	f04f 0c04 	mov.w	ip, #4
341823e8:	fa0c f707 	lsl.w	r7, ip, r7
341823ec:	433e      	orrs	r6, r7
341823ee:	e6b7      	b.n	34182160 <HAL_GPIO_Init+0x128>
341823f0:	f04f 0c09 	mov.w	ip, #9
341823f4:	fa0c f707 	lsl.w	r7, ip, r7
341823f8:	433e      	orrs	r6, r7
341823fa:	e6b1      	b.n	34182160 <HAL_GPIO_Init+0x128>
341823fc:	f04f 0c06 	mov.w	ip, #6
34182400:	fa0c f707 	lsl.w	r7, ip, r7
34182404:	433e      	orrs	r6, r7
34182406:	e6ab      	b.n	34182160 <HAL_GPIO_Init+0x128>
34182408:	f04f 0c07 	mov.w	ip, #7
3418240c:	fa0c f707 	lsl.w	r7, ip, r7
34182410:	433e      	orrs	r6, r7
34182412:	e6a5      	b.n	34182160 <HAL_GPIO_Init+0x128>
34182414:	f04f 0c08 	mov.w	ip, #8
34182418:	fa0c f707 	lsl.w	r7, ip, r7
3418241c:	433e      	orrs	r6, r7
3418241e:	e69f      	b.n	34182160 <HAL_GPIO_Init+0x128>
34182420:	f04f 0c0a 	mov.w	ip, #10
34182424:	fa0c f707 	lsl.w	r7, ip, r7
34182428:	433e      	orrs	r6, r7
3418242a:	e699      	b.n	34182160 <HAL_GPIO_Init+0x128>

3418242c <HAL_GPIO_WritePin>:
3418242c:	b10a      	cbz	r2, 34182432 <HAL_GPIO_WritePin+0x6>
3418242e:	6181      	str	r1, [r0, #24]
34182430:	4770      	bx	lr
34182432:	6281      	str	r1, [r0, #40]	@ 0x28
34182434:	4770      	bx	lr
34182436:	bf00      	nop

34182438 <HAL_PWREx_ConfigSupply>:
34182438:	b538      	push	{r3, r4, r5, lr}
3418243a:	4c0b      	ldr	r4, [pc, #44]	@ (34182468 <HAL_PWREx_ConfigSupply+0x30>)
3418243c:	6823      	ldr	r3, [r4, #0]
3418243e:	f023 0304 	bic.w	r3, r3, #4
34182442:	4303      	orrs	r3, r0
34182444:	6023      	str	r3, [r4, #0]
34182446:	f7ff fd8b 	bl	34181f60 <HAL_GetTick>
3418244a:	4605      	mov	r5, r0
3418244c:	e005      	b.n	3418245a <HAL_PWREx_ConfigSupply+0x22>
3418244e:	f7ff fd87 	bl	34181f60 <HAL_GetTick>
34182452:	1b40      	subs	r0, r0, r5
34182454:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
34182458:	d804      	bhi.n	34182464 <HAL_PWREx_ConfigSupply+0x2c>
3418245a:	6a23      	ldr	r3, [r4, #32]
3418245c:	039b      	lsls	r3, r3, #14
3418245e:	d5f6      	bpl.n	3418244e <HAL_PWREx_ConfigSupply+0x16>
34182460:	2000      	movs	r0, #0
34182462:	bd38      	pop	{r3, r4, r5, pc}
34182464:	2001      	movs	r0, #1
34182466:	bd38      	pop	{r3, r4, r5, pc}
34182468:	56024800 	.word	0x56024800

3418246c <HAL_PWREx_ControlVoltageScaling>:
3418246c:	b538      	push	{r3, r4, r5, lr}
3418246e:	4c0b      	ldr	r4, [pc, #44]	@ (3418249c <HAL_PWREx_ControlVoltageScaling+0x30>)
34182470:	6a23      	ldr	r3, [r4, #32]
34182472:	f023 0301 	bic.w	r3, r3, #1
34182476:	4303      	orrs	r3, r0
34182478:	6223      	str	r3, [r4, #32]
3418247a:	f7ff fd71 	bl	34181f60 <HAL_GetTick>
3418247e:	4605      	mov	r5, r0
34182480:	e005      	b.n	3418248e <HAL_PWREx_ControlVoltageScaling+0x22>
34182482:	f7ff fd6d 	bl	34181f60 <HAL_GetTick>
34182486:	1b40      	subs	r0, r0, r5
34182488:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
3418248c:	d804      	bhi.n	34182498 <HAL_PWREx_ControlVoltageScaling+0x2c>
3418248e:	6a23      	ldr	r3, [r4, #32]
34182490:	079b      	lsls	r3, r3, #30
34182492:	d5f6      	bpl.n	34182482 <HAL_PWREx_ControlVoltageScaling+0x16>
34182494:	2000      	movs	r0, #0
34182496:	bd38      	pop	{r3, r4, r5, pc}
34182498:	2001      	movs	r0, #1
3418249a:	bd38      	pop	{r3, r4, r5, pc}
3418249c:	56024800 	.word	0x56024800

341824a0 <RCC_IC_CheckPLLSources>:
341824a0:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
341824a4:	d042      	beq.n	3418252c <RCC_IC_CheckPLLSources+0x8c>
341824a6:	d813      	bhi.n	341824d0 <RCC_IC_CheckPLLSources+0x30>
341824a8:	2800      	cmp	r0, #0
341824aa:	d048      	beq.n	3418253e <RCC_IC_CheckPLLSources+0x9e>
341824ac:	4b2e      	ldr	r3, [pc, #184]	@ (34182568 <RCC_IC_CheckPLLSources+0xc8>)
341824ae:	685a      	ldr	r2, [r3, #4]
341824b0:	0590      	lsls	r0, r2, #22
341824b2:	d554      	bpl.n	3418255e <RCC_IC_CheckPLLSources+0xbe>
341824b4:	2001      	movs	r0, #1
341824b6:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341824ba:	d017      	beq.n	341824ec <RCC_IC_CheckPLLSources+0x4c>
341824bc:	d81f      	bhi.n	341824fe <RCC_IC_CheckPLLSources+0x5e>
341824be:	b361      	cbz	r1, 3418251a <RCC_IC_CheckPLLSources+0x7a>
341824c0:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
341824c4:	d127      	bne.n	34182516 <RCC_IC_CheckPLLSources+0x76>
341824c6:	4b28      	ldr	r3, [pc, #160]	@ (34182568 <RCC_IC_CheckPLLSources+0xc8>)
341824c8:	685a      	ldr	r2, [r3, #4]
341824ca:	0592      	lsls	r2, r2, #22
341824cc:	d540      	bpl.n	34182550 <RCC_IC_CheckPLLSources+0xb0>
341824ce:	4770      	bx	lr
341824d0:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
341824d4:	d141      	bne.n	3418255a <RCC_IC_CheckPLLSources+0xba>
341824d6:	4b24      	ldr	r3, [pc, #144]	@ (34182568 <RCC_IC_CheckPLLSources+0xc8>)
341824d8:	685a      	ldr	r2, [r3, #4]
341824da:	0510      	lsls	r0, r2, #20
341824dc:	d4ea      	bmi.n	341824b4 <RCC_IC_CheckPLLSources+0x14>
341824de:	f8d3 00b0 	ldr.w	r0, [r3, #176]	@ 0xb0
341824e2:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341824e6:	f3c0 60c0 	ubfx	r0, r0, #27, #1
341824ea:	d1e7      	bne.n	341824bc <RCC_IC_CheckPLLSources+0x1c>
341824ec:	4b1e      	ldr	r3, [pc, #120]	@ (34182568 <RCC_IC_CheckPLLSources+0xc8>)
341824ee:	685a      	ldr	r2, [r3, #4]
341824f0:	0551      	lsls	r1, r2, #21
341824f2:	d4ec      	bmi.n	341824ce <RCC_IC_CheckPLLSources+0x2e>
341824f4:	f8d3 30a0 	ldr.w	r3, [r3, #160]	@ 0xa0
341824f8:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
341824fc:	4770      	bx	lr
341824fe:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182502:	d108      	bne.n	34182516 <RCC_IC_CheckPLLSources+0x76>
34182504:	4b18      	ldr	r3, [pc, #96]	@ (34182568 <RCC_IC_CheckPLLSources+0xc8>)
34182506:	685a      	ldr	r2, [r3, #4]
34182508:	0512      	lsls	r2, r2, #20
3418250a:	bf5c      	itt	pl
3418250c:	f8d3 30b0 	ldrpl.w	r3, [r3, #176]	@ 0xb0
34182510:	ea00 60d3 	andpl.w	r0, r0, r3, lsr #27
34182514:	4770      	bx	lr
34182516:	2000      	movs	r0, #0
34182518:	4770      	bx	lr
3418251a:	4b13      	ldr	r3, [pc, #76]	@ (34182568 <RCC_IC_CheckPLLSources+0xc8>)
3418251c:	685a      	ldr	r2, [r3, #4]
3418251e:	05d1      	lsls	r1, r2, #23
34182520:	d4d5      	bmi.n	341824ce <RCC_IC_CheckPLLSources+0x2e>
34182522:	f8d3 3080 	ldr.w	r3, [r3, #128]	@ 0x80
34182526:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
3418252a:	4770      	bx	lr
3418252c:	4b0e      	ldr	r3, [pc, #56]	@ (34182568 <RCC_IC_CheckPLLSources+0xc8>)
3418252e:	685a      	ldr	r2, [r3, #4]
34182530:	0552      	lsls	r2, r2, #21
34182532:	d4bf      	bmi.n	341824b4 <RCC_IC_CheckPLLSources+0x14>
34182534:	f8d3 00a0 	ldr.w	r0, [r3, #160]	@ 0xa0
34182538:	f3c0 60c0 	ubfx	r0, r0, #27, #1
3418253c:	e7bb      	b.n	341824b6 <RCC_IC_CheckPLLSources+0x16>
3418253e:	4b0a      	ldr	r3, [pc, #40]	@ (34182568 <RCC_IC_CheckPLLSources+0xc8>)
34182540:	685a      	ldr	r2, [r3, #4]
34182542:	05d2      	lsls	r2, r2, #23
34182544:	d4b6      	bmi.n	341824b4 <RCC_IC_CheckPLLSources+0x14>
34182546:	f8d3 0080 	ldr.w	r0, [r3, #128]	@ 0x80
3418254a:	f3c0 60c0 	ubfx	r0, r0, #27, #1
3418254e:	e7b2      	b.n	341824b6 <RCC_IC_CheckPLLSources+0x16>
34182550:	f8d3 3090 	ldr.w	r3, [r3, #144]	@ 0x90
34182554:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34182558:	4770      	bx	lr
3418255a:	2000      	movs	r0, #0
3418255c:	e7ab      	b.n	341824b6 <RCC_IC_CheckPLLSources+0x16>
3418255e:	f8d3 0090 	ldr.w	r0, [r3, #144]	@ 0x90
34182562:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34182566:	e7a6      	b.n	341824b6 <RCC_IC_CheckPLLSources+0x16>
34182568:	56028000 	.word	0x56028000

3418256c <RCC_PLL_Config>:
3418256c:	680b      	ldr	r3, [r1, #0]
3418256e:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
34182572:	2b02      	cmp	r3, #2
34182574:	460c      	mov	r4, r1
34182576:	4e66      	ldr	r6, [pc, #408]	@ (34182710 <RCC_PLL_Config+0x1a4>)
34182578:	f8df 91a8 	ldr.w	r9, [pc, #424]	@ 34182724 <RCC_PLL_Config+0x1b8>
3418257c:	ea4f 1700 	mov.w	r7, r0, lsl #4
34182580:	d007      	beq.n	34182592 <RCC_PLL_Config+0x26>
34182582:	2b03      	cmp	r3, #3
34182584:	d06b      	beq.n	3418265e <RCC_PLL_Config+0xf2>
34182586:	2b01      	cmp	r3, #1
34182588:	f000 8091 	beq.w	341826ae <RCC_PLL_Config+0x142>
3418258c:	2000      	movs	r0, #0
3418258e:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34182592:	f44f 7580 	mov.w	r5, #256	@ 0x100
34182596:	4b5f      	ldr	r3, [pc, #380]	@ (34182714 <RCC_PLL_Config+0x1a8>)
34182598:	4085      	lsls	r5, r0
3418259a:	601d      	str	r5, [r3, #0]
3418259c:	f7ff fce0 	bl	34181f60 <HAL_GetTick>
341825a0:	f8df a17c 	ldr.w	sl, [pc, #380]	@ 34182720 <RCC_PLL_Config+0x1b4>
341825a4:	4680      	mov	r8, r0
341825a6:	e005      	b.n	341825b4 <RCC_PLL_Config+0x48>
341825a8:	f7ff fcda 	bl	34181f60 <HAL_GetTick>
341825ac:	eba0 0308 	sub.w	r3, r0, r8
341825b0:	2b01      	cmp	r3, #1
341825b2:	d851      	bhi.n	34182658 <RCC_PLL_Config+0xec>
341825b4:	f8da 3004 	ldr.w	r3, [sl, #4]
341825b8:	ea35 0303 	bics.w	r3, r5, r3
341825bc:	d0f4      	beq.n	341825a8 <RCC_PLL_Config+0x3c>
341825be:	f857 3009 	ldr.w	r3, [r7, r9]
341825c2:	4a55      	ldr	r2, [pc, #340]	@ (34182718 <RCC_PLL_Config+0x1ac>)
341825c4:	f043 0304 	orr.w	r3, r3, #4
341825c8:	f847 3009 	str.w	r3, [r7, r9]
341825cc:	59bb      	ldr	r3, [r7, r6]
341825ce:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
341825d2:	51bb      	str	r3, [r7, r6]
341825d4:	6923      	ldr	r3, [r4, #16]
341825d6:	68a1      	ldr	r1, [r4, #8]
341825d8:	021b      	lsls	r3, r3, #8
341825da:	ea43 5301 	orr.w	r3, r3, r1, lsl #20
341825de:	6861      	ldr	r1, [r4, #4]
341825e0:	59b8      	ldr	r0, [r7, r6]
341825e2:	430b      	orrs	r3, r1
341825e4:	494d      	ldr	r1, [pc, #308]	@ (3418271c <RCC_PLL_Config+0x1b0>)
341825e6:	4001      	ands	r1, r0
341825e8:	430b      	orrs	r3, r1
341825ea:	51bb      	str	r3, [r7, r6]
341825ec:	69a3      	ldr	r3, [r4, #24]
341825ee:	f857 1009 	ldr.w	r1, [r7, r9]
341825f2:	6960      	ldr	r0, [r4, #20]
341825f4:	061b      	lsls	r3, r3, #24
341825f6:	f021 517c 	bic.w	r1, r1, #1056964608	@ 0x3f000000
341825fa:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
341825fe:	430b      	orrs	r3, r1
34182600:	f847 3009 	str.w	r3, [r7, r9]
34182604:	58bb      	ldr	r3, [r7, r2]
34182606:	68e1      	ldr	r1, [r4, #12]
34182608:	f003 437f 	and.w	r3, r3, #4278190080	@ 0xff000000
3418260c:	430b      	orrs	r3, r1
3418260e:	50bb      	str	r3, [r7, r2]
34182610:	f857 3009 	ldr.w	r3, [r7, r9]
34182614:	f023 0308 	bic.w	r3, r3, #8
34182618:	f847 3009 	str.w	r3, [r7, r9]
3418261c:	68e3      	ldr	r3, [r4, #12]
3418261e:	b12b      	cbz	r3, 3418262c <RCC_PLL_Config+0xc0>
34182620:	f857 3009 	ldr.w	r3, [r7, r9]
34182624:	f043 030a 	orr.w	r3, r3, #10
34182628:	f847 3009 	str.w	r3, [r7, r9]
3418262c:	f857 3009 	ldr.w	r3, [r7, r9]
34182630:	4e3b      	ldr	r6, [pc, #236]	@ (34182720 <RCC_PLL_Config+0x1b4>)
34182632:	f043 4380 	orr.w	r3, r3, #1073741824	@ 0x40000000
34182636:	f043 0301 	orr.w	r3, r3, #1
3418263a:	f847 3009 	str.w	r3, [r7, r9]
3418263e:	f8c6 5800 	str.w	r5, [r6, #2048]	@ 0x800
34182642:	f7ff fc8d 	bl	34181f60 <HAL_GetTick>
34182646:	4604      	mov	r4, r0
34182648:	6873      	ldr	r3, [r6, #4]
3418264a:	421d      	tst	r5, r3
3418264c:	d19e      	bne.n	3418258c <RCC_PLL_Config+0x20>
3418264e:	f7ff fc87 	bl	34181f60 <HAL_GetTick>
34182652:	1b00      	subs	r0, r0, r4
34182654:	2801      	cmp	r0, #1
34182656:	d9f7      	bls.n	34182648 <RCC_PLL_Config+0xdc>
34182658:	2003      	movs	r0, #3
3418265a:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418265e:	684b      	ldr	r3, [r1, #4]
34182660:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34182664:	d04e      	beq.n	34182704 <RCC_PLL_Config+0x198>
34182666:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418266a:	d046      	beq.n	341826fa <RCC_PLL_Config+0x18e>
3418266c:	2b00      	cmp	r3, #0
3418266e:	d03e      	beq.n	341826ee <RCC_PLL_Config+0x182>
34182670:	f44f 7580 	mov.w	r5, #256	@ 0x100
34182674:	4b27      	ldr	r3, [pc, #156]	@ (34182714 <RCC_PLL_Config+0x1a8>)
34182676:	4085      	lsls	r5, r0
34182678:	601d      	str	r5, [r3, #0]
3418267a:	f7ff fc71 	bl	34181f60 <HAL_GetTick>
3418267e:	f8df 90a0 	ldr.w	r9, [pc, #160]	@ 34182720 <RCC_PLL_Config+0x1b4>
34182682:	4680      	mov	r8, r0
34182684:	e005      	b.n	34182692 <RCC_PLL_Config+0x126>
34182686:	f7ff fc6b 	bl	34181f60 <HAL_GetTick>
3418268a:	eba0 0308 	sub.w	r3, r0, r8
3418268e:	2b01      	cmp	r3, #1
34182690:	d8e2      	bhi.n	34182658 <RCC_PLL_Config+0xec>
34182692:	f8d9 3004 	ldr.w	r3, [r9, #4]
34182696:	ea35 0303 	bics.w	r3, r5, r3
3418269a:	d0f4      	beq.n	34182686 <RCC_PLL_Config+0x11a>
3418269c:	59bb      	ldr	r3, [r7, r6]
3418269e:	6862      	ldr	r2, [r4, #4]
341826a0:	f023 43f0 	bic.w	r3, r3, #2013265920	@ 0x78000000
341826a4:	4313      	orrs	r3, r2
341826a6:	f043 6300 	orr.w	r3, r3, #134217728	@ 0x8000000
341826aa:	51bb      	str	r3, [r7, r6]
341826ac:	e76e      	b.n	3418258c <RCC_PLL_Config+0x20>
341826ae:	f44f 7480 	mov.w	r4, #256	@ 0x100
341826b2:	f857 3009 	ldr.w	r3, [r7, r9]
341826b6:	4084      	lsls	r4, r0
341826b8:	f023 4380 	bic.w	r3, r3, #1073741824	@ 0x40000000
341826bc:	f847 3009 	str.w	r3, [r7, r9]
341826c0:	4b14      	ldr	r3, [pc, #80]	@ (34182714 <RCC_PLL_Config+0x1a8>)
341826c2:	f8df 805c 	ldr.w	r8, [pc, #92]	@ 34182720 <RCC_PLL_Config+0x1b4>
341826c6:	601c      	str	r4, [r3, #0]
341826c8:	f7ff fc4a 	bl	34181f60 <HAL_GetTick>
341826cc:	4605      	mov	r5, r0
341826ce:	e004      	b.n	341826da <RCC_PLL_Config+0x16e>
341826d0:	f7ff fc46 	bl	34181f60 <HAL_GetTick>
341826d4:	1b43      	subs	r3, r0, r5
341826d6:	2b01      	cmp	r3, #1
341826d8:	d8be      	bhi.n	34182658 <RCC_PLL_Config+0xec>
341826da:	f8d8 3004 	ldr.w	r3, [r8, #4]
341826de:	ea34 0303 	bics.w	r3, r4, r3
341826e2:	d0f5      	beq.n	341826d0 <RCC_PLL_Config+0x164>
341826e4:	59bb      	ldr	r3, [r7, r6]
341826e6:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
341826ea:	51bb      	str	r3, [r7, r6]
341826ec:	e74e      	b.n	3418258c <RCC_PLL_Config+0x20>
341826ee:	4b0c      	ldr	r3, [pc, #48]	@ (34182720 <RCC_PLL_Config+0x1b4>)
341826f0:	685b      	ldr	r3, [r3, #4]
341826f2:	0719      	lsls	r1, r3, #28
341826f4:	d4bc      	bmi.n	34182670 <RCC_PLL_Config+0x104>
341826f6:	2001      	movs	r0, #1
341826f8:	e749      	b.n	3418258e <RCC_PLL_Config+0x22>
341826fa:	4b09      	ldr	r3, [pc, #36]	@ (34182720 <RCC_PLL_Config+0x1b4>)
341826fc:	685b      	ldr	r3, [r3, #4]
341826fe:	06db      	lsls	r3, r3, #27
34182700:	d4b6      	bmi.n	34182670 <RCC_PLL_Config+0x104>
34182702:	e7f8      	b.n	341826f6 <RCC_PLL_Config+0x18a>
34182704:	4b06      	ldr	r3, [pc, #24]	@ (34182720 <RCC_PLL_Config+0x1b4>)
34182706:	685b      	ldr	r3, [r3, #4]
34182708:	075a      	lsls	r2, r3, #29
3418270a:	d4b1      	bmi.n	34182670 <RCC_PLL_Config+0x104>
3418270c:	e7f3      	b.n	341826f6 <RCC_PLL_Config+0x18a>
3418270e:	bf00      	nop
34182710:	56028080 	.word	0x56028080
34182714:	56029000 	.word	0x56029000
34182718:	56028084 	.word	0x56028084
3418271c:	8c0000ff 	.word	0x8c0000ff
34182720:	56028000 	.word	0x56028000
34182724:	56028088 	.word	0x56028088

34182728 <HAL_RCC_OscConfig>:
34182728:	2800      	cmp	r0, #0
3418272a:	f000 8291 	beq.w	34182c50 <HAL_RCC_OscConfig+0x528>
3418272e:	4b9a      	ldr	r3, [pc, #616]	@ (34182998 <HAL_RCC_OscConfig+0x270>)
34182730:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34182734:	6a1d      	ldr	r5, [r3, #32]
34182736:	6a1e      	ldr	r6, [r3, #32]
34182738:	f8d3 7080 	ldr.w	r7, [r3, #128]	@ 0x80
3418273c:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34182740:	b083      	sub	sp, #12
34182742:	f002 48e0 	and.w	r8, r2, #1879048192	@ 0x70000000
34182746:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
3418274a:	4604      	mov	r4, r0
3418274c:	f002 4be0 	and.w	fp, r2, #1879048192	@ 0x70000000
34182750:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34182754:	685b      	ldr	r3, [r3, #4]
34182756:	f405 1540 	and.w	r5, r5, #3145728	@ 0x300000
3418275a:	9300      	str	r3, [sp, #0]
3418275c:	f002 43e0 	and.w	r3, r2, #1879048192	@ 0x70000000
34182760:	9301      	str	r3, [sp, #4]
34182762:	6803      	ldr	r3, [r0, #0]
34182764:	f006 5640 	and.w	r6, r6, #805306368	@ 0x30000000
34182768:	07d9      	lsls	r1, r3, #31
3418276a:	f007 47e0 	and.w	r7, r7, #1879048192	@ 0x70000000
3418276e:	d53c      	bpl.n	341827ea <HAL_RCC_OscConfig+0xc2>
34182770:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
34182774:	f000 80dd 	beq.w	34182932 <HAL_RCC_OscConfig+0x20a>
34182778:	f1b6 5f00 	cmp.w	r6, #536870912	@ 0x20000000
3418277c:	f000 80d9 	beq.w	34182932 <HAL_RCC_OscConfig+0x20a>
34182780:	f1b7 5f00 	cmp.w	r7, #536870912	@ 0x20000000
34182784:	f000 80d1 	beq.w	3418292a <HAL_RCC_OscConfig+0x202>
34182788:	f1b8 5f00 	cmp.w	r8, #536870912	@ 0x20000000
3418278c:	f000 8276 	beq.w	34182c7c <HAL_RCC_OscConfig+0x554>
34182790:	f1bb 5f00 	cmp.w	fp, #536870912	@ 0x20000000
34182794:	f000 82f1 	beq.w	34182d7a <HAL_RCC_OscConfig+0x652>
34182798:	9b01      	ldr	r3, [sp, #4]
3418279a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418279e:	f000 82f1 	beq.w	34182d84 <HAL_RCC_OscConfig+0x65c>
341827a2:	6863      	ldr	r3, [r4, #4]
341827a4:	2b10      	cmp	r3, #16
341827a6:	f000 833e 	beq.w	34182e26 <HAL_RCC_OscConfig+0x6fe>
341827aa:	2b00      	cmp	r3, #0
341827ac:	f040 827c 	bne.w	34182ca8 <HAL_RCC_OscConfig+0x580>
341827b0:	2210      	movs	r2, #16
341827b2:	4b7a      	ldr	r3, [pc, #488]	@ (3418299c <HAL_RCC_OscConfig+0x274>)
341827b4:	601a      	str	r2, [r3, #0]
341827b6:	4a78      	ldr	r2, [pc, #480]	@ (34182998 <HAL_RCC_OscConfig+0x270>)
341827b8:	6d53      	ldr	r3, [r2, #84]	@ 0x54
341827ba:	f423 33c0 	bic.w	r3, r3, #98304	@ 0x18000
341827be:	6553      	str	r3, [r2, #84]	@ 0x54
341827c0:	f7ff fbce 	bl	34181f60 <HAL_GetTick>
341827c4:	6863      	ldr	r3, [r4, #4]
341827c6:	4681      	mov	r9, r0
341827c8:	f8df a1cc 	ldr.w	sl, [pc, #460]	@ 34182998 <HAL_RCC_OscConfig+0x270>
341827cc:	2b00      	cmp	r3, #0
341827ce:	f000 8266 	beq.w	34182c9e <HAL_RCC_OscConfig+0x576>
341827d2:	e005      	b.n	341827e0 <HAL_RCC_OscConfig+0xb8>
341827d4:	f7ff fbc4 	bl	34181f60 <HAL_GetTick>
341827d8:	eba0 0009 	sub.w	r0, r0, r9
341827dc:	2864      	cmp	r0, #100	@ 0x64
341827de:	d83c      	bhi.n	3418285a <HAL_RCC_OscConfig+0x132>
341827e0:	f8da 3004 	ldr.w	r3, [sl, #4]
341827e4:	06db      	lsls	r3, r3, #27
341827e6:	d5f5      	bpl.n	341827d4 <HAL_RCC_OscConfig+0xac>
341827e8:	6823      	ldr	r3, [r4, #0]
341827ea:	0799      	lsls	r1, r3, #30
341827ec:	d439      	bmi.n	34182862 <HAL_RCC_OscConfig+0x13a>
341827ee:	06d9      	lsls	r1, r3, #27
341827f0:	d553      	bpl.n	3418289a <HAL_RCC_OscConfig+0x172>
341827f2:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
341827f6:	f000 8189 	beq.w	34182b0c <HAL_RCC_OscConfig+0x3e4>
341827fa:	f1b6 5f80 	cmp.w	r6, #268435456	@ 0x10000000
341827fe:	f000 8185 	beq.w	34182b0c <HAL_RCC_OscConfig+0x3e4>
34182802:	f1b7 5f80 	cmp.w	r7, #268435456	@ 0x10000000
34182806:	f000 817d 	beq.w	34182b04 <HAL_RCC_OscConfig+0x3dc>
3418280a:	f1b8 5f80 	cmp.w	r8, #268435456	@ 0x10000000
3418280e:	f000 830e 	beq.w	34182e2e <HAL_RCC_OscConfig+0x706>
34182812:	f1bb 5f80 	cmp.w	fp, #268435456	@ 0x10000000
34182816:	f000 8288 	beq.w	34182d2a <HAL_RCC_OscConfig+0x602>
3418281a:	9a01      	ldr	r2, [sp, #4]
3418281c:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34182820:	f000 8288 	beq.w	34182d34 <HAL_RCC_OscConfig+0x60c>
34182824:	69e3      	ldr	r3, [r4, #28]
34182826:	2b00      	cmp	r3, #0
34182828:	f000 832c 	beq.w	34182e84 <HAL_RCC_OscConfig+0x75c>
3418282c:	2204      	movs	r2, #4
3418282e:	4f5a      	ldr	r7, [pc, #360]	@ (34182998 <HAL_RCC_OscConfig+0x270>)
34182830:	6a21      	ldr	r1, [r4, #32]
34182832:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
34182834:	f423 7300 	bic.w	r3, r3, #512	@ 0x200
34182838:	430b      	orrs	r3, r1
3418283a:	647b      	str	r3, [r7, #68]	@ 0x44
3418283c:	f8c7 2800 	str.w	r2, [r7, #2048]	@ 0x800
34182840:	f7ff fb8e 	bl	34181f60 <HAL_GetTick>
34182844:	4680      	mov	r8, r0
34182846:	687b      	ldr	r3, [r7, #4]
34182848:	075a      	lsls	r2, r3, #29
3418284a:	f100 8329 	bmi.w	34182ea0 <HAL_RCC_OscConfig+0x778>
3418284e:	f7ff fb87 	bl	34181f60 <HAL_GetTick>
34182852:	eba0 0308 	sub.w	r3, r0, r8
34182856:	2b01      	cmp	r3, #1
34182858:	d9f5      	bls.n	34182846 <HAL_RCC_OscConfig+0x11e>
3418285a:	2003      	movs	r0, #3
3418285c:	b003      	add	sp, #12
3418285e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34182862:	b13d      	cbz	r5, 34182874 <HAL_RCC_OscConfig+0x14c>
34182864:	b136      	cbz	r6, 34182874 <HAL_RCC_OscConfig+0x14c>
34182866:	2f00      	cmp	r7, #0
34182868:	f040 81bd 	bne.w	34182be6 <HAL_RCC_OscConfig+0x4be>
3418286c:	9a00      	ldr	r2, [sp, #0]
3418286e:	05d2      	lsls	r2, r2, #23
34182870:	f140 81b9 	bpl.w	34182be6 <HAL_RCC_OscConfig+0x4be>
34182874:	68e2      	ldr	r2, [r4, #12]
34182876:	2a00      	cmp	r2, #0
34182878:	d05d      	beq.n	34182936 <HAL_RCC_OscConfig+0x20e>
3418287a:	4947      	ldr	r1, [pc, #284]	@ (34182998 <HAL_RCC_OscConfig+0x270>)
3418287c:	6920      	ldr	r0, [r4, #16]
3418287e:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
34182880:	f422 72c0 	bic.w	r2, r2, #384	@ 0x180
34182884:	4302      	orrs	r2, r0
34182886:	648a      	str	r2, [r1, #72]	@ 0x48
34182888:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
3418288a:	6960      	ldr	r0, [r4, #20]
3418288c:	f422 02fe 	bic.w	r2, r2, #8323072	@ 0x7f0000
34182890:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34182894:	648a      	str	r2, [r1, #72]	@ 0x48
34182896:	06d9      	lsls	r1, r3, #27
34182898:	d4ab      	bmi.n	341827f2 <HAL_RCC_OscConfig+0xca>
3418289a:	071f      	lsls	r7, r3, #28
3418289c:	d516      	bpl.n	341828cc <HAL_RCC_OscConfig+0x1a4>
3418289e:	69a3      	ldr	r3, [r4, #24]
341828a0:	2b00      	cmp	r3, #0
341828a2:	f000 81d7 	beq.w	34182c54 <HAL_RCC_OscConfig+0x52c>
341828a6:	2301      	movs	r3, #1
341828a8:	f8df 80ec 	ldr.w	r8, [pc, #236]	@ 34182998 <HAL_RCC_OscConfig+0x270>
341828ac:	f8c8 3800 	str.w	r3, [r8, #2048]	@ 0x800
341828b0:	f7ff fb56 	bl	34181f60 <HAL_GetTick>
341828b4:	4607      	mov	r7, r0
341828b6:	e004      	b.n	341828c2 <HAL_RCC_OscConfig+0x19a>
341828b8:	f7ff fb52 	bl	34181f60 <HAL_GetTick>
341828bc:	1bc0      	subs	r0, r0, r7
341828be:	2801      	cmp	r0, #1
341828c0:	d8cb      	bhi.n	3418285a <HAL_RCC_OscConfig+0x132>
341828c2:	f8d8 3004 	ldr.w	r3, [r8, #4]
341828c6:	07d8      	lsls	r0, r3, #31
341828c8:	d5f6      	bpl.n	341828b8 <HAL_RCC_OscConfig+0x190>
341828ca:	6823      	ldr	r3, [r4, #0]
341828cc:	075a      	lsls	r2, r3, #29
341828ce:	d536      	bpl.n	3418293e <HAL_RCC_OscConfig+0x216>
341828d0:	68a3      	ldr	r3, [r4, #8]
341828d2:	2b02      	cmp	r3, #2
341828d4:	f000 824d 	beq.w	34182d72 <HAL_RCC_OscConfig+0x64a>
341828d8:	2b00      	cmp	r3, #0
341828da:	f000 8168 	beq.w	34182bae <HAL_RCC_OscConfig+0x486>
341828de:	f248 0202 	movw	r2, #32770	@ 0x8002
341828e2:	4293      	cmp	r3, r2
341828e4:	f000 82eb 	beq.w	34182ebe <HAL_RCC_OscConfig+0x796>
341828e8:	4a2d      	ldr	r2, [pc, #180]	@ (341829a0 <HAL_RCC_OscConfig+0x278>)
341828ea:	2102      	movs	r1, #2
341828ec:	4293      	cmp	r3, r2
341828ee:	f000 82f3 	beq.w	34182ed8 <HAL_RCC_OscConfig+0x7b0>
341828f2:	4a2a      	ldr	r2, [pc, #168]	@ (3418299c <HAL_RCC_OscConfig+0x274>)
341828f4:	4b28      	ldr	r3, [pc, #160]	@ (34182998 <HAL_RCC_OscConfig+0x270>)
341828f6:	6011      	str	r1, [r2, #0]
341828f8:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341828fa:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
341828fe:	641a      	str	r2, [r3, #64]	@ 0x40
34182900:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182902:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182906:	641a      	str	r2, [r3, #64]	@ 0x40
34182908:	f7ff fb2a 	bl	34181f60 <HAL_GetTick>
3418290c:	4607      	mov	r7, r0
3418290e:	f8df 8088 	ldr.w	r8, [pc, #136]	@ 34182998 <HAL_RCC_OscConfig+0x270>
34182912:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182916:	079b      	lsls	r3, r3, #30
34182918:	d411      	bmi.n	3418293e <HAL_RCC_OscConfig+0x216>
3418291a:	f7ff fb21 	bl	34181f60 <HAL_GetTick>
3418291e:	f241 3388 	movw	r3, #5000	@ 0x1388
34182922:	1bc0      	subs	r0, r0, r7
34182924:	4298      	cmp	r0, r3
34182926:	d9f4      	bls.n	34182912 <HAL_RCC_OscConfig+0x1ea>
34182928:	e797      	b.n	3418285a <HAL_RCC_OscConfig+0x132>
3418292a:	9b00      	ldr	r3, [sp, #0]
3418292c:	05da      	lsls	r2, r3, #23
3418292e:	f57f af2b 	bpl.w	34182788 <HAL_RCC_OscConfig+0x60>
34182932:	6863      	ldr	r3, [r4, #4]
34182934:	b9a3      	cbnz	r3, 34182960 <HAL_RCC_OscConfig+0x238>
34182936:	2001      	movs	r0, #1
34182938:	b003      	add	sp, #12
3418293a:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418293e:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
34182940:	bb82      	cbnz	r2, 341829a4 <HAL_RCC_OscConfig+0x27c>
34182942:	6c62      	ldr	r2, [r4, #68]	@ 0x44
34182944:	2a00      	cmp	r2, #0
34182946:	d161      	bne.n	34182a0c <HAL_RCC_OscConfig+0x2e4>
34182948:	6e22      	ldr	r2, [r4, #96]	@ 0x60
3418294a:	2a00      	cmp	r2, #0
3418294c:	f040 809c 	bne.w	34182a88 <HAL_RCC_OscConfig+0x360>
34182950:	6fe2      	ldr	r2, [r4, #124]	@ 0x7c
34182952:	2a00      	cmp	r2, #0
34182954:	f040 80ea 	bne.w	34182b2c <HAL_RCC_OscConfig+0x404>
34182958:	2000      	movs	r0, #0
3418295a:	b003      	add	sp, #12
3418295c:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34182960:	f7ff fafe 	bl	34181f60 <HAL_GetTick>
34182964:	f8df a030 	ldr.w	sl, [pc, #48]	@ 34182998 <HAL_RCC_OscConfig+0x270>
34182968:	4681      	mov	r9, r0
3418296a:	e006      	b.n	3418297a <HAL_RCC_OscConfig+0x252>
3418296c:	f7ff faf8 	bl	34181f60 <HAL_GetTick>
34182970:	eba0 0009 	sub.w	r0, r0, r9
34182974:	2864      	cmp	r0, #100	@ 0x64
34182976:	f63f af70 	bhi.w	3418285a <HAL_RCC_OscConfig+0x132>
3418297a:	f8da 3004 	ldr.w	r3, [sl, #4]
3418297e:	06da      	lsls	r2, r3, #27
34182980:	d5f4      	bpl.n	3418296c <HAL_RCC_OscConfig+0x244>
34182982:	f7ff faed 	bl	34181f60 <HAL_GetTick>
34182986:	4681      	mov	r9, r0
34182988:	f7ff faea 	bl	34181f60 <HAL_GetTick>
3418298c:	eba0 0009 	sub.w	r0, r0, r9
34182990:	2801      	cmp	r0, #1
34182992:	d9f9      	bls.n	34182988 <HAL_RCC_OscConfig+0x260>
34182994:	e728      	b.n	341827e8 <HAL_RCC_OscConfig+0xc0>
34182996:	bf00      	nop
34182998:	56028000 	.word	0x56028000
3418299c:	56029000 	.word	0x56029000
341829a0:	00018002 	.word	0x00018002
341829a4:	4fb8      	ldr	r7, [pc, #736]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
341829a6:	6ba3      	ldr	r3, [r4, #56]	@ 0x38
341829a8:	6b20      	ldr	r0, [r4, #48]	@ 0x30
341829aa:	f8d7 1080 	ldr.w	r1, [r7, #128]	@ 0x80
341829ae:	021b      	lsls	r3, r3, #8
341829b0:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
341829b4:	6ae0      	ldr	r0, [r4, #44]	@ 0x2c
341829b6:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
341829ba:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
341829be:	4303      	orrs	r3, r0
341829c0:	4299      	cmp	r1, r3
341829c2:	f000 81e4 	beq.w	34182d8e <HAL_RCC_OscConfig+0x666>
341829c6:	4bb0      	ldr	r3, [pc, #704]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
341829c8:	685b      	ldr	r3, [r3, #4]
341829ca:	4baf      	ldr	r3, [pc, #700]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
341829cc:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
341829d0:	f8d3 10c4 	ldr.w	r1, [r3, #196]	@ 0xc4
341829d4:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
341829d8:	f8d3 00d8 	ldr.w	r0, [r3, #216]	@ 0xd8
341829dc:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
341829e0:	f000 81ad 	beq.w	34182d3e <HAL_RCC_OscConfig+0x616>
341829e4:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
341829e8:	d108      	bne.n	341829fc <HAL_RCC_OscConfig+0x2d4>
341829ea:	f012 5f40 	tst.w	r2, #805306368	@ 0x30000000
341829ee:	d0a2      	beq.n	34182936 <HAL_RCC_OscConfig+0x20e>
341829f0:	f010 5f40 	tst.w	r0, #805306368	@ 0x30000000
341829f4:	d09f      	beq.n	34182936 <HAL_RCC_OscConfig+0x20e>
341829f6:	f013 5f40 	tst.w	r3, #805306368	@ 0x30000000
341829fa:	d09c      	beq.n	34182936 <HAL_RCC_OscConfig+0x20e>
341829fc:	2000      	movs	r0, #0
341829fe:	f104 0128 	add.w	r1, r4, #40	@ 0x28
34182a02:	f7ff fdb3 	bl	3418256c <RCC_PLL_Config>
34182a06:	2800      	cmp	r0, #0
34182a08:	d09b      	beq.n	34182942 <HAL_RCC_OscConfig+0x21a>
34182a0a:	e794      	b.n	34182936 <HAL_RCC_OscConfig+0x20e>
34182a0c:	4f9e      	ldr	r7, [pc, #632]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
34182a0e:	6d63      	ldr	r3, [r4, #84]	@ 0x54
34182a10:	6ce0      	ldr	r0, [r4, #76]	@ 0x4c
34182a12:	f8d7 1090 	ldr.w	r1, [r7, #144]	@ 0x90
34182a16:	021b      	lsls	r3, r3, #8
34182a18:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182a1c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34182a1e:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182a22:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182a26:	4303      	orrs	r3, r0
34182a28:	4299      	cmp	r1, r3
34182a2a:	f000 81d6 	beq.w	34182dda <HAL_RCC_OscConfig+0x6b2>
34182a2e:	4b96      	ldr	r3, [pc, #600]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
34182a30:	685b      	ldr	r3, [r3, #4]
34182a32:	4b95      	ldr	r3, [pc, #596]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
34182a34:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182a38:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182a3c:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182a40:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182a44:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182a48:	f000 817e 	beq.w	34182d48 <HAL_RCC_OscConfig+0x620>
34182a4c:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182a50:	d111      	bne.n	34182a76 <HAL_RCC_OscConfig+0x34e>
34182a52:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182a56:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34182a5a:	f43f af6c 	beq.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182a5e:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182a62:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
34182a66:	f43f af66 	beq.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182a6a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182a6e:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34182a72:	f43f af60 	beq.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182a76:	2001      	movs	r0, #1
34182a78:	f104 0144 	add.w	r1, r4, #68	@ 0x44
34182a7c:	f7ff fd76 	bl	3418256c <RCC_PLL_Config>
34182a80:	2800      	cmp	r0, #0
34182a82:	f43f af61 	beq.w	34182948 <HAL_RCC_OscConfig+0x220>
34182a86:	e756      	b.n	34182936 <HAL_RCC_OscConfig+0x20e>
34182a88:	4f7f      	ldr	r7, [pc, #508]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
34182a8a:	6f23      	ldr	r3, [r4, #112]	@ 0x70
34182a8c:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
34182a8e:	f8d7 10a0 	ldr.w	r1, [r7, #160]	@ 0xa0
34182a92:	021b      	lsls	r3, r3, #8
34182a94:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182a98:	6e60      	ldr	r0, [r4, #100]	@ 0x64
34182a9a:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182a9e:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182aa2:	4303      	orrs	r3, r0
34182aa4:	4299      	cmp	r1, r3
34182aa6:	f000 81c7 	beq.w	34182e38 <HAL_RCC_OscConfig+0x710>
34182aaa:	4b77      	ldr	r3, [pc, #476]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
34182aac:	685b      	ldr	r3, [r3, #4]
34182aae:	4b76      	ldr	r3, [pc, #472]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
34182ab0:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182ab4:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182ab8:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182abc:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182ac0:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182ac4:	f000 8147 	beq.w	34182d56 <HAL_RCC_OscConfig+0x62e>
34182ac8:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182acc:	d111      	bne.n	34182af2 <HAL_RCC_OscConfig+0x3ca>
34182ace:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182ad2:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
34182ad6:	f43f af2e 	beq.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182ada:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182ade:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34182ae2:	f43f af28 	beq.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182ae6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182aea:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34182aee:	f43f af22 	beq.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182af2:	2002      	movs	r0, #2
34182af4:	f104 0160 	add.w	r1, r4, #96	@ 0x60
34182af8:	f7ff fd38 	bl	3418256c <RCC_PLL_Config>
34182afc:	2800      	cmp	r0, #0
34182afe:	f43f af27 	beq.w	34182950 <HAL_RCC_OscConfig+0x228>
34182b02:	e718      	b.n	34182936 <HAL_RCC_OscConfig+0x20e>
34182b04:	9a00      	ldr	r2, [sp, #0]
34182b06:	05d2      	lsls	r2, r2, #23
34182b08:	f57f ae7f 	bpl.w	3418280a <HAL_RCC_OscConfig+0xe2>
34182b0c:	69e2      	ldr	r2, [r4, #28]
34182b0e:	2a00      	cmp	r2, #0
34182b10:	f43f af11 	beq.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182b14:	495c      	ldr	r1, [pc, #368]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
34182b16:	6a60      	ldr	r0, [r4, #36]	@ 0x24
34182b18:	6c4a      	ldr	r2, [r1, #68]	@ 0x44
34182b1a:	071f      	lsls	r7, r3, #28
34182b1c:	f422 12f8 	bic.w	r2, r2, #2031616	@ 0x1f0000
34182b20:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34182b24:	644a      	str	r2, [r1, #68]	@ 0x44
34182b26:	f57f aed1 	bpl.w	341828cc <HAL_RCC_OscConfig+0x1a4>
34182b2a:	e6b8      	b.n	3418289e <HAL_RCC_OscConfig+0x176>
34182b2c:	4f56      	ldr	r7, [pc, #344]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
34182b2e:	f8d4 308c 	ldr.w	r3, [r4, #140]	@ 0x8c
34182b32:	f8d4 0084 	ldr.w	r0, [r4, #132]	@ 0x84
34182b36:	f8d7 10b0 	ldr.w	r1, [r7, #176]	@ 0xb0
34182b3a:	021b      	lsls	r3, r3, #8
34182b3c:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182b40:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
34182b44:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182b48:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182b4c:	4303      	orrs	r3, r0
34182b4e:	4299      	cmp	r1, r3
34182b50:	f000 80bc 	beq.w	34182ccc <HAL_RCC_OscConfig+0x5a4>
34182b54:	4b4c      	ldr	r3, [pc, #304]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
34182b56:	685b      	ldr	r3, [r3, #4]
34182b58:	4b4b      	ldr	r3, [pc, #300]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
34182b5a:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182b5e:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182b62:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182b66:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182b6a:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182b6e:	f000 80f9 	beq.w	34182d64 <HAL_RCC_OscConfig+0x63c>
34182b72:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182b76:	d111      	bne.n	34182b9c <HAL_RCC_OscConfig+0x474>
34182b78:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182b7c:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
34182b80:	f43f aed9 	beq.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182b84:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182b88:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182b8c:	f43f aed3 	beq.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182b90:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182b94:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182b98:	f43f aecd 	beq.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182b9c:	2003      	movs	r0, #3
34182b9e:	f104 017c 	add.w	r1, r4, #124	@ 0x7c
34182ba2:	f7ff fce3 	bl	3418256c <RCC_PLL_Config>
34182ba6:	3800      	subs	r0, #0
34182ba8:	bf18      	it	ne
34182baa:	2001      	movne	r0, #1
34182bac:	e6c4      	b.n	34182938 <HAL_RCC_OscConfig+0x210>
34182bae:	2202      	movs	r2, #2
34182bb0:	4b36      	ldr	r3, [pc, #216]	@ (34182c8c <HAL_RCC_OscConfig+0x564>)
34182bb2:	4f35      	ldr	r7, [pc, #212]	@ (34182c88 <HAL_RCC_OscConfig+0x560>)
34182bb4:	601a      	str	r2, [r3, #0]
34182bb6:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182bb8:	f423 3380 	bic.w	r3, r3, #65536	@ 0x10000
34182bbc:	643b      	str	r3, [r7, #64]	@ 0x40
34182bbe:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182bc0:	f423 4300 	bic.w	r3, r3, #32768	@ 0x8000
34182bc4:	643b      	str	r3, [r7, #64]	@ 0x40
34182bc6:	f7ff f9cb 	bl	34181f60 <HAL_GetTick>
34182bca:	4680      	mov	r8, r0
34182bcc:	687b      	ldr	r3, [r7, #4]
34182bce:	0798      	lsls	r0, r3, #30
34182bd0:	f57f aeb5 	bpl.w	3418293e <HAL_RCC_OscConfig+0x216>
34182bd4:	f7ff f9c4 	bl	34181f60 <HAL_GetTick>
34182bd8:	f241 3388 	movw	r3, #5000	@ 0x1388
34182bdc:	eba0 0008 	sub.w	r0, r0, r8
34182be0:	4298      	cmp	r0, r3
34182be2:	d9f3      	bls.n	34182bcc <HAL_RCC_OscConfig+0x4a4>
34182be4:	e639      	b.n	3418285a <HAL_RCC_OscConfig+0x132>
34182be6:	f1b8 0f00 	cmp.w	r8, #0
34182bea:	f000 8099 	beq.w	34182d20 <HAL_RCC_OscConfig+0x5f8>
34182bee:	f1bb 0f00 	cmp.w	fp, #0
34182bf2:	d103      	bne.n	34182bfc <HAL_RCC_OscConfig+0x4d4>
34182bf4:	9a00      	ldr	r2, [sp, #0]
34182bf6:	0551      	lsls	r1, r2, #21
34182bf8:	f53f ae3c 	bmi.w	34182874 <HAL_RCC_OscConfig+0x14c>
34182bfc:	9a01      	ldr	r2, [sp, #4]
34182bfe:	b91a      	cbnz	r2, 34182c08 <HAL_RCC_OscConfig+0x4e0>
34182c00:	9a00      	ldr	r2, [sp, #0]
34182c02:	0512      	lsls	r2, r2, #20
34182c04:	f53f ae36 	bmi.w	34182874 <HAL_RCC_OscConfig+0x14c>
34182c08:	68e3      	ldr	r3, [r4, #12]
34182c0a:	2b00      	cmp	r3, #0
34182c0c:	f000 8170 	beq.w	34182ef0 <HAL_RCC_OscConfig+0x7c8>
34182c10:	2308      	movs	r3, #8
34182c12:	f8df 9074 	ldr.w	r9, [pc, #116]	@ 34182c88 <HAL_RCC_OscConfig+0x560>
34182c16:	f8c9 3800 	str.w	r3, [r9, #2048]	@ 0x800
34182c1a:	f7ff f9a1 	bl	34181f60 <HAL_GetTick>
34182c1e:	4682      	mov	sl, r0
34182c20:	f8d9 3004 	ldr.w	r3, [r9, #4]
34182c24:	071b      	lsls	r3, r3, #28
34182c26:	f140 8171 	bpl.w	34182f0c <HAL_RCC_OscConfig+0x7e4>
34182c2a:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
34182c2e:	6922      	ldr	r2, [r4, #16]
34182c30:	f423 73c0 	bic.w	r3, r3, #384	@ 0x180
34182c34:	4313      	orrs	r3, r2
34182c36:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182c3a:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
34182c3e:	6962      	ldr	r2, [r4, #20]
34182c40:	f423 03fe 	bic.w	r3, r3, #8323072	@ 0x7f0000
34182c44:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182c48:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182c4c:	6823      	ldr	r3, [r4, #0]
34182c4e:	e5ce      	b.n	341827ee <HAL_RCC_OscConfig+0xc6>
34182c50:	2001      	movs	r0, #1
34182c52:	4770      	bx	lr
34182c54:	2201      	movs	r2, #1
34182c56:	4b0d      	ldr	r3, [pc, #52]	@ (34182c8c <HAL_RCC_OscConfig+0x564>)
34182c58:	f8df 802c 	ldr.w	r8, [pc, #44]	@ 34182c88 <HAL_RCC_OscConfig+0x560>
34182c5c:	601a      	str	r2, [r3, #0]
34182c5e:	f7ff f97f 	bl	34181f60 <HAL_GetTick>
34182c62:	4607      	mov	r7, r0
34182c64:	e005      	b.n	34182c72 <HAL_RCC_OscConfig+0x54a>
34182c66:	f7ff f97b 	bl	34181f60 <HAL_GetTick>
34182c6a:	1bc0      	subs	r0, r0, r7
34182c6c:	2801      	cmp	r0, #1
34182c6e:	f63f adf4 	bhi.w	3418285a <HAL_RCC_OscConfig+0x132>
34182c72:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182c76:	07d9      	lsls	r1, r3, #31
34182c78:	d4f5      	bmi.n	34182c66 <HAL_RCC_OscConfig+0x53e>
34182c7a:	e626      	b.n	341828ca <HAL_RCC_OscConfig+0x1a2>
34182c7c:	9b00      	ldr	r3, [sp, #0]
34182c7e:	059b      	lsls	r3, r3, #22
34182c80:	f53f ae57 	bmi.w	34182932 <HAL_RCC_OscConfig+0x20a>
34182c84:	e584      	b.n	34182790 <HAL_RCC_OscConfig+0x68>
34182c86:	bf00      	nop
34182c88:	56028000 	.word	0x56028000
34182c8c:	56029000 	.word	0x56029000
34182c90:	f7ff f966 	bl	34181f60 <HAL_GetTick>
34182c94:	eba0 0009 	sub.w	r0, r0, r9
34182c98:	2864      	cmp	r0, #100	@ 0x64
34182c9a:	f63f adde 	bhi.w	3418285a <HAL_RCC_OscConfig+0x132>
34182c9e:	f8da 3004 	ldr.w	r3, [sl, #4]
34182ca2:	06d8      	lsls	r0, r3, #27
34182ca4:	d4f4      	bmi.n	34182c90 <HAL_RCC_OscConfig+0x568>
34182ca6:	e59f      	b.n	341827e8 <HAL_RCC_OscConfig+0xc0>
34182ca8:	f248 0210 	movw	r2, #32784	@ 0x8010
34182cac:	4293      	cmp	r3, r2
34182cae:	f000 813c 	beq.w	34182f2a <HAL_RCC_OscConfig+0x802>
34182cb2:	4aaf      	ldr	r2, [pc, #700]	@ (34182f70 <HAL_RCC_OscConfig+0x848>)
34182cb4:	4293      	cmp	r3, r2
34182cb6:	f47f ad7b 	bne.w	341827b0 <HAL_RCC_OscConfig+0x88>
34182cba:	2110      	movs	r1, #16
34182cbc:	4bad      	ldr	r3, [pc, #692]	@ (34182f74 <HAL_RCC_OscConfig+0x84c>)
34182cbe:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182cc0:	f442 32c0 	orr.w	r2, r2, #98304	@ 0x18000
34182cc4:	655a      	str	r2, [r3, #84]	@ 0x54
34182cc6:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182cca:	e579      	b.n	341827c0 <HAL_RCC_OscConfig+0x98>
34182ccc:	f8d7 30b4 	ldr.w	r3, [r7, #180]	@ 0xb4
34182cd0:	f8d4 1088 	ldr.w	r1, [r4, #136]	@ 0x88
34182cd4:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182cd8:	428b      	cmp	r3, r1
34182cda:	f47f af3b 	bne.w	34182b54 <HAL_RCC_OscConfig+0x42c>
34182cde:	f8d4 3094 	ldr.w	r3, [r4, #148]	@ 0x94
34182ce2:	f8d7 10b8 	ldr.w	r1, [r7, #184]	@ 0xb8
34182ce6:	f8d4 0090 	ldr.w	r0, [r4, #144]	@ 0x90
34182cea:	061b      	lsls	r3, r3, #24
34182cec:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182cf0:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182cf4:	4299      	cmp	r1, r3
34182cf6:	f47f af2d 	bne.w	34182b54 <HAL_RCC_OscConfig+0x42c>
34182cfa:	687b      	ldr	r3, [r7, #4]
34182cfc:	0518      	lsls	r0, r3, #20
34182cfe:	f100 818d 	bmi.w	3418301c <HAL_RCC_OscConfig+0x8f4>
34182d02:	f8d7 30b0 	ldr.w	r3, [r7, #176]	@ 0xb0
34182d06:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182d0a:	687b      	ldr	r3, [r7, #4]
34182d0c:	f040 8166 	bne.w	34182fdc <HAL_RCC_OscConfig+0x8b4>
34182d10:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34182d14:	f040 81be 	bne.w	34183094 <HAL_RCC_OscConfig+0x96c>
34182d18:	2a01      	cmp	r2, #1
34182d1a:	f43f ae1d 	beq.w	34182958 <HAL_RCC_OscConfig+0x230>
34182d1e:	e71b      	b.n	34182b58 <HAL_RCC_OscConfig+0x430>
34182d20:	9a00      	ldr	r2, [sp, #0]
34182d22:	0590      	lsls	r0, r2, #22
34182d24:	f53f ada6 	bmi.w	34182874 <HAL_RCC_OscConfig+0x14c>
34182d28:	e761      	b.n	34182bee <HAL_RCC_OscConfig+0x4c6>
34182d2a:	9a00      	ldr	r2, [sp, #0]
34182d2c:	0550      	lsls	r0, r2, #21
34182d2e:	f53f aeed 	bmi.w	34182b0c <HAL_RCC_OscConfig+0x3e4>
34182d32:	e572      	b.n	3418281a <HAL_RCC_OscConfig+0xf2>
34182d34:	9a00      	ldr	r2, [sp, #0]
34182d36:	0511      	lsls	r1, r2, #20
34182d38:	f57f ad74 	bpl.w	34182824 <HAL_RCC_OscConfig+0xfc>
34182d3c:	e6e6      	b.n	34182b0c <HAL_RCC_OscConfig+0x3e4>
34182d3e:	f011 5f40 	tst.w	r1, #805306368	@ 0x30000000
34182d42:	f47f ae4f 	bne.w	341829e4 <HAL_RCC_OscConfig+0x2bc>
34182d46:	e5f6      	b.n	34182936 <HAL_RCC_OscConfig+0x20e>
34182d48:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182d4c:	f1b0 5f80 	cmp.w	r0, #268435456	@ 0x10000000
34182d50:	f47f ae7c 	bne.w	34182a4c <HAL_RCC_OscConfig+0x324>
34182d54:	e5ef      	b.n	34182936 <HAL_RCC_OscConfig+0x20e>
34182d56:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182d5a:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34182d5e:	f47f aeb3 	bne.w	34182ac8 <HAL_RCC_OscConfig+0x3a0>
34182d62:	e5e8      	b.n	34182936 <HAL_RCC_OscConfig+0x20e>
34182d64:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182d68:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34182d6c:	f47f af01 	bne.w	34182b72 <HAL_RCC_OscConfig+0x44a>
34182d70:	e5e1      	b.n	34182936 <HAL_RCC_OscConfig+0x20e>
34182d72:	4a80      	ldr	r2, [pc, #512]	@ (34182f74 <HAL_RCC_OscConfig+0x84c>)
34182d74:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182d78:	e5c6      	b.n	34182908 <HAL_RCC_OscConfig+0x1e0>
34182d7a:	9b00      	ldr	r3, [sp, #0]
34182d7c:	0558      	lsls	r0, r3, #21
34182d7e:	f53f add8 	bmi.w	34182932 <HAL_RCC_OscConfig+0x20a>
34182d82:	e509      	b.n	34182798 <HAL_RCC_OscConfig+0x70>
34182d84:	9b00      	ldr	r3, [sp, #0]
34182d86:	0519      	lsls	r1, r3, #20
34182d88:	f57f ad0b 	bpl.w	341827a2 <HAL_RCC_OscConfig+0x7a>
34182d8c:	e5d1      	b.n	34182932 <HAL_RCC_OscConfig+0x20a>
34182d8e:	f8d7 3084 	ldr.w	r3, [r7, #132]	@ 0x84
34182d92:	6b61      	ldr	r1, [r4, #52]	@ 0x34
34182d94:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182d98:	428b      	cmp	r3, r1
34182d9a:	f47f ae14 	bne.w	341829c6 <HAL_RCC_OscConfig+0x29e>
34182d9e:	6c23      	ldr	r3, [r4, #64]	@ 0x40
34182da0:	f8d7 1088 	ldr.w	r1, [r7, #136]	@ 0x88
34182da4:	6be0      	ldr	r0, [r4, #60]	@ 0x3c
34182da6:	061b      	lsls	r3, r3, #24
34182da8:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182dac:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182db0:	4299      	cmp	r1, r3
34182db2:	f47f ae08 	bne.w	341829c6 <HAL_RCC_OscConfig+0x29e>
34182db6:	687b      	ldr	r3, [r7, #4]
34182db8:	05d9      	lsls	r1, r3, #23
34182dba:	f100 80f0 	bmi.w	34182f9e <HAL_RCC_OscConfig+0x876>
34182dbe:	f8d7 3080 	ldr.w	r3, [r7, #128]	@ 0x80
34182dc2:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182dc6:	687b      	ldr	r3, [r7, #4]
34182dc8:	f040 80e3 	bne.w	34182f92 <HAL_RCC_OscConfig+0x86a>
34182dcc:	05d8      	lsls	r0, r3, #23
34182dce:	f100 8149 	bmi.w	34183064 <HAL_RCC_OscConfig+0x93c>
34182dd2:	2a01      	cmp	r2, #1
34182dd4:	f43f adb5 	beq.w	34182942 <HAL_RCC_OscConfig+0x21a>
34182dd8:	e5f7      	b.n	341829ca <HAL_RCC_OscConfig+0x2a2>
34182dda:	f8d7 3094 	ldr.w	r3, [r7, #148]	@ 0x94
34182dde:	6d21      	ldr	r1, [r4, #80]	@ 0x50
34182de0:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182de4:	428b      	cmp	r3, r1
34182de6:	f47f ae22 	bne.w	34182a2e <HAL_RCC_OscConfig+0x306>
34182dea:	6de3      	ldr	r3, [r4, #92]	@ 0x5c
34182dec:	f8d7 1098 	ldr.w	r1, [r7, #152]	@ 0x98
34182df0:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34182df2:	061b      	lsls	r3, r3, #24
34182df4:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182df8:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182dfc:	4299      	cmp	r1, r3
34182dfe:	f47f ae16 	bne.w	34182a2e <HAL_RCC_OscConfig+0x306>
34182e02:	687b      	ldr	r3, [r7, #4]
34182e04:	059b      	lsls	r3, r3, #22
34182e06:	f100 80a4 	bmi.w	34182f52 <HAL_RCC_OscConfig+0x82a>
34182e0a:	f8d7 3090 	ldr.w	r3, [r7, #144]	@ 0x90
34182e0e:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182e12:	687b      	ldr	r3, [r7, #4]
34182e14:	f040 8096 	bne.w	34182f44 <HAL_RCC_OscConfig+0x81c>
34182e18:	059f      	lsls	r7, r3, #22
34182e1a:	f100 811c 	bmi.w	34183056 <HAL_RCC_OscConfig+0x92e>
34182e1e:	2a01      	cmp	r2, #1
34182e20:	f43f ad92 	beq.w	34182948 <HAL_RCC_OscConfig+0x220>
34182e24:	e605      	b.n	34182a32 <HAL_RCC_OscConfig+0x30a>
34182e26:	4a53      	ldr	r2, [pc, #332]	@ (34182f74 <HAL_RCC_OscConfig+0x84c>)
34182e28:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182e2c:	e4c8      	b.n	341827c0 <HAL_RCC_OscConfig+0x98>
34182e2e:	9a00      	ldr	r2, [sp, #0]
34182e30:	0597      	lsls	r7, r2, #22
34182e32:	f53f ae6b 	bmi.w	34182b0c <HAL_RCC_OscConfig+0x3e4>
34182e36:	e4ec      	b.n	34182812 <HAL_RCC_OscConfig+0xea>
34182e38:	f8d7 30a4 	ldr.w	r3, [r7, #164]	@ 0xa4
34182e3c:	6ee1      	ldr	r1, [r4, #108]	@ 0x6c
34182e3e:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182e42:	428b      	cmp	r3, r1
34182e44:	f47f ae31 	bne.w	34182aaa <HAL_RCC_OscConfig+0x382>
34182e48:	6fa3      	ldr	r3, [r4, #120]	@ 0x78
34182e4a:	f8d7 10a8 	ldr.w	r1, [r7, #168]	@ 0xa8
34182e4e:	6f60      	ldr	r0, [r4, #116]	@ 0x74
34182e50:	061b      	lsls	r3, r3, #24
34182e52:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182e56:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182e5a:	4299      	cmp	r1, r3
34182e5c:	f47f ae25 	bne.w	34182aaa <HAL_RCC_OscConfig+0x382>
34182e60:	687b      	ldr	r3, [r7, #4]
34182e62:	055b      	lsls	r3, r3, #21
34182e64:	f100 80c1 	bmi.w	34182fea <HAL_RCC_OscConfig+0x8c2>
34182e68:	f8d7 30a0 	ldr.w	r3, [r7, #160]	@ 0xa0
34182e6c:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182e70:	687b      	ldr	r3, [r7, #4]
34182e72:	f040 80ad 	bne.w	34182fd0 <HAL_RCC_OscConfig+0x8a8>
34182e76:	055f      	lsls	r7, r3, #21
34182e78:	f100 80ef 	bmi.w	3418305a <HAL_RCC_OscConfig+0x932>
34182e7c:	2a01      	cmp	r2, #1
34182e7e:	f43f ad67 	beq.w	34182950 <HAL_RCC_OscConfig+0x228>
34182e82:	e614      	b.n	34182aae <HAL_RCC_OscConfig+0x386>
34182e84:	2204      	movs	r2, #4
34182e86:	4b3c      	ldr	r3, [pc, #240]	@ (34182f78 <HAL_RCC_OscConfig+0x850>)
34182e88:	f8df 80e8 	ldr.w	r8, [pc, #232]	@ 34182f74 <HAL_RCC_OscConfig+0x84c>
34182e8c:	601a      	str	r2, [r3, #0]
34182e8e:	f7ff f867 	bl	34181f60 <HAL_GetTick>
34182e92:	4607      	mov	r7, r0
34182e94:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182e98:	075b      	lsls	r3, r3, #29
34182e9a:	d40a      	bmi.n	34182eb2 <HAL_RCC_OscConfig+0x78a>
34182e9c:	6823      	ldr	r3, [r4, #0]
34182e9e:	e4fc      	b.n	3418289a <HAL_RCC_OscConfig+0x172>
34182ea0:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
34182ea2:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34182ea4:	f423 13f8 	bic.w	r3, r3, #2031616	@ 0x1f0000
34182ea8:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182eac:	647b      	str	r3, [r7, #68]	@ 0x44
34182eae:	6823      	ldr	r3, [r4, #0]
34182eb0:	e4f3      	b.n	3418289a <HAL_RCC_OscConfig+0x172>
34182eb2:	f7ff f855 	bl	34181f60 <HAL_GetTick>
34182eb6:	1bc3      	subs	r3, r0, r7
34182eb8:	2b01      	cmp	r3, #1
34182eba:	d9eb      	bls.n	34182e94 <HAL_RCC_OscConfig+0x76c>
34182ebc:	e4cd      	b.n	3418285a <HAL_RCC_OscConfig+0x132>
34182ebe:	2102      	movs	r1, #2
34182ec0:	4b2c      	ldr	r3, [pc, #176]	@ (34182f74 <HAL_RCC_OscConfig+0x84c>)
34182ec2:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182ec4:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182ec8:	641a      	str	r2, [r3, #64]	@ 0x40
34182eca:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182ecc:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182ed0:	641a      	str	r2, [r3, #64]	@ 0x40
34182ed2:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182ed6:	e517      	b.n	34182908 <HAL_RCC_OscConfig+0x1e0>
34182ed8:	4b26      	ldr	r3, [pc, #152]	@ (34182f74 <HAL_RCC_OscConfig+0x84c>)
34182eda:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182edc:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182ee0:	641a      	str	r2, [r3, #64]	@ 0x40
34182ee2:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182ee4:	f442 3280 	orr.w	r2, r2, #65536	@ 0x10000
34182ee8:	641a      	str	r2, [r3, #64]	@ 0x40
34182eea:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182eee:	e50b      	b.n	34182908 <HAL_RCC_OscConfig+0x1e0>
34182ef0:	2208      	movs	r2, #8
34182ef2:	4b21      	ldr	r3, [pc, #132]	@ (34182f78 <HAL_RCC_OscConfig+0x850>)
34182ef4:	f8df a07c 	ldr.w	sl, [pc, #124]	@ 34182f74 <HAL_RCC_OscConfig+0x84c>
34182ef8:	601a      	str	r2, [r3, #0]
34182efa:	f7ff f831 	bl	34181f60 <HAL_GetTick>
34182efe:	4681      	mov	r9, r0
34182f00:	f8da 3004 	ldr.w	r3, [sl, #4]
34182f04:	0718      	lsls	r0, r3, #28
34182f06:	d409      	bmi.n	34182f1c <HAL_RCC_OscConfig+0x7f4>
34182f08:	6823      	ldr	r3, [r4, #0]
34182f0a:	e470      	b.n	341827ee <HAL_RCC_OscConfig+0xc6>
34182f0c:	f7ff f828 	bl	34181f60 <HAL_GetTick>
34182f10:	eba0 030a 	sub.w	r3, r0, sl
34182f14:	2b01      	cmp	r3, #1
34182f16:	f67f ae83 	bls.w	34182c20 <HAL_RCC_OscConfig+0x4f8>
34182f1a:	e49e      	b.n	3418285a <HAL_RCC_OscConfig+0x132>
34182f1c:	f7ff f820 	bl	34181f60 <HAL_GetTick>
34182f20:	eba0 0309 	sub.w	r3, r0, r9
34182f24:	2b01      	cmp	r3, #1
34182f26:	d9eb      	bls.n	34182f00 <HAL_RCC_OscConfig+0x7d8>
34182f28:	e497      	b.n	3418285a <HAL_RCC_OscConfig+0x132>
34182f2a:	2110      	movs	r1, #16
34182f2c:	4b11      	ldr	r3, [pc, #68]	@ (34182f74 <HAL_RCC_OscConfig+0x84c>)
34182f2e:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182f30:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182f34:	655a      	str	r2, [r3, #84]	@ 0x54
34182f36:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182f38:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182f3c:	655a      	str	r2, [r3, #84]	@ 0x54
34182f3e:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182f42:	e43d      	b.n	341827c0 <HAL_RCC_OscConfig+0x98>
34182f44:	0598      	lsls	r0, r3, #22
34182f46:	f100 8081 	bmi.w	3418304c <HAL_RCC_OscConfig+0x924>
34182f4a:	2a03      	cmp	r2, #3
34182f4c:	f43f acfc 	beq.w	34182948 <HAL_RCC_OscConfig+0x220>
34182f50:	e56f      	b.n	34182a32 <HAL_RCC_OscConfig+0x30a>
34182f52:	687b      	ldr	r3, [r7, #4]
34182f54:	0599      	lsls	r1, r3, #22
34182f56:	f100 808a 	bmi.w	3418306e <HAL_RCC_OscConfig+0x946>
34182f5a:	2a02      	cmp	r2, #2
34182f5c:	f47f ad69 	bne.w	34182a32 <HAL_RCC_OscConfig+0x30a>
34182f60:	f44f 7300 	mov.w	r3, #512	@ 0x200
34182f64:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182f68:	f7fe fffa 	bl	34181f60 <HAL_GetTick>
34182f6c:	4680      	mov	r8, r0
34182f6e:	e00c      	b.n	34182f8a <HAL_RCC_OscConfig+0x862>
34182f70:	00018010 	.word	0x00018010
34182f74:	56028000 	.word	0x56028000
34182f78:	56029000 	.word	0x56029000
34182f7c:	f7fe fff0 	bl	34181f60 <HAL_GetTick>
34182f80:	eba0 0008 	sub.w	r0, r0, r8
34182f84:	2801      	cmp	r0, #1
34182f86:	f63f acd6 	bhi.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182f8a:	687b      	ldr	r3, [r7, #4]
34182f8c:	059a      	lsls	r2, r3, #22
34182f8e:	d5f5      	bpl.n	34182f7c <HAL_RCC_OscConfig+0x854>
34182f90:	e4da      	b.n	34182948 <HAL_RCC_OscConfig+0x220>
34182f92:	05d9      	lsls	r1, r3, #23
34182f94:	d46d      	bmi.n	34183072 <HAL_RCC_OscConfig+0x94a>
34182f96:	2a03      	cmp	r2, #3
34182f98:	f43f acd3 	beq.w	34182942 <HAL_RCC_OscConfig+0x21a>
34182f9c:	e515      	b.n	341829ca <HAL_RCC_OscConfig+0x2a2>
34182f9e:	687b      	ldr	r3, [r7, #4]
34182fa0:	05db      	lsls	r3, r3, #23
34182fa2:	d468      	bmi.n	34183076 <HAL_RCC_OscConfig+0x94e>
34182fa4:	2a02      	cmp	r2, #2
34182fa6:	f47f ad10 	bne.w	341829ca <HAL_RCC_OscConfig+0x2a2>
34182faa:	f44f 7380 	mov.w	r3, #256	@ 0x100
34182fae:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182fb2:	f7fe ffd5 	bl	34181f60 <HAL_GetTick>
34182fb6:	4680      	mov	r8, r0
34182fb8:	e006      	b.n	34182fc8 <HAL_RCC_OscConfig+0x8a0>
34182fba:	f7fe ffd1 	bl	34181f60 <HAL_GetTick>
34182fbe:	eba0 0008 	sub.w	r0, r0, r8
34182fc2:	2801      	cmp	r0, #1
34182fc4:	f63f acb7 	bhi.w	34182936 <HAL_RCC_OscConfig+0x20e>
34182fc8:	687b      	ldr	r3, [r7, #4]
34182fca:	05da      	lsls	r2, r3, #23
34182fcc:	d5f5      	bpl.n	34182fba <HAL_RCC_OscConfig+0x892>
34182fce:	e4b8      	b.n	34182942 <HAL_RCC_OscConfig+0x21a>
34182fd0:	0558      	lsls	r0, r3, #21
34182fd2:	d452      	bmi.n	3418307a <HAL_RCC_OscConfig+0x952>
34182fd4:	2a03      	cmp	r2, #3
34182fd6:	f43f acbb 	beq.w	34182950 <HAL_RCC_OscConfig+0x228>
34182fda:	e568      	b.n	34182aae <HAL_RCC_OscConfig+0x386>
34182fdc:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34182fe0:	d14f      	bne.n	34183082 <HAL_RCC_OscConfig+0x95a>
34182fe2:	2a03      	cmp	r2, #3
34182fe4:	f43f acb8 	beq.w	34182958 <HAL_RCC_OscConfig+0x230>
34182fe8:	e5b6      	b.n	34182b58 <HAL_RCC_OscConfig+0x430>
34182fea:	687b      	ldr	r3, [r7, #4]
34182fec:	0559      	lsls	r1, r3, #21
34182fee:	d446      	bmi.n	3418307e <HAL_RCC_OscConfig+0x956>
34182ff0:	2a02      	cmp	r2, #2
34182ff2:	f47f ad5c 	bne.w	34182aae <HAL_RCC_OscConfig+0x386>
34182ff6:	f44f 6380 	mov.w	r3, #1024	@ 0x400
34182ffa:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182ffe:	f7fe ffaf 	bl	34181f60 <HAL_GetTick>
34183002:	4680      	mov	r8, r0
34183004:	e006      	b.n	34183014 <HAL_RCC_OscConfig+0x8ec>
34183006:	f7fe ffab 	bl	34181f60 <HAL_GetTick>
3418300a:	eba0 0008 	sub.w	r0, r0, r8
3418300e:	2801      	cmp	r0, #1
34183010:	f63f ac91 	bhi.w	34182936 <HAL_RCC_OscConfig+0x20e>
34183014:	687b      	ldr	r3, [r7, #4]
34183016:	055b      	lsls	r3, r3, #21
34183018:	d5f5      	bpl.n	34183006 <HAL_RCC_OscConfig+0x8de>
3418301a:	e499      	b.n	34182950 <HAL_RCC_OscConfig+0x228>
3418301c:	687b      	ldr	r3, [r7, #4]
3418301e:	0519      	lsls	r1, r3, #20
34183020:	d436      	bmi.n	34183090 <HAL_RCC_OscConfig+0x968>
34183022:	2a02      	cmp	r2, #2
34183024:	f47f ad98 	bne.w	34182b58 <HAL_RCC_OscConfig+0x430>
34183028:	f44f 6300 	mov.w	r3, #2048	@ 0x800
3418302c:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34183030:	f7fe ff96 	bl	34181f60 <HAL_GetTick>
34183034:	4604      	mov	r4, r0
34183036:	e005      	b.n	34183044 <HAL_RCC_OscConfig+0x91c>
34183038:	f7fe ff92 	bl	34181f60 <HAL_GetTick>
3418303c:	1b00      	subs	r0, r0, r4
3418303e:	2801      	cmp	r0, #1
34183040:	f63f ac79 	bhi.w	34182936 <HAL_RCC_OscConfig+0x20e>
34183044:	687b      	ldr	r3, [r7, #4]
34183046:	051b      	lsls	r3, r3, #20
34183048:	d5f6      	bpl.n	34183038 <HAL_RCC_OscConfig+0x910>
3418304a:	e485      	b.n	34182958 <HAL_RCC_OscConfig+0x230>
3418304c:	2303      	movs	r3, #3
3418304e:	429a      	cmp	r2, r3
34183050:	f43f ac7a 	beq.w	34182948 <HAL_RCC_OscConfig+0x220>
34183054:	e4ed      	b.n	34182a32 <HAL_RCC_OscConfig+0x30a>
34183056:	2301      	movs	r3, #1
34183058:	e7f9      	b.n	3418304e <HAL_RCC_OscConfig+0x926>
3418305a:	2301      	movs	r3, #1
3418305c:	429a      	cmp	r2, r3
3418305e:	f43f ac77 	beq.w	34182950 <HAL_RCC_OscConfig+0x228>
34183062:	e524      	b.n	34182aae <HAL_RCC_OscConfig+0x386>
34183064:	2301      	movs	r3, #1
34183066:	429a      	cmp	r2, r3
34183068:	f43f ac6b 	beq.w	34182942 <HAL_RCC_OscConfig+0x21a>
3418306c:	e4ad      	b.n	341829ca <HAL_RCC_OscConfig+0x2a2>
3418306e:	2302      	movs	r3, #2
34183070:	e7ed      	b.n	3418304e <HAL_RCC_OscConfig+0x926>
34183072:	2303      	movs	r3, #3
34183074:	e7f7      	b.n	34183066 <HAL_RCC_OscConfig+0x93e>
34183076:	2302      	movs	r3, #2
34183078:	e7f5      	b.n	34183066 <HAL_RCC_OscConfig+0x93e>
3418307a:	2303      	movs	r3, #3
3418307c:	e7ee      	b.n	3418305c <HAL_RCC_OscConfig+0x934>
3418307e:	2302      	movs	r3, #2
34183080:	e7ec      	b.n	3418305c <HAL_RCC_OscConfig+0x934>
34183082:	2303      	movs	r3, #3
34183084:	429a      	cmp	r2, r3
34183086:	f04f 0000 	mov.w	r0, #0
3418308a:	f43f ac55 	beq.w	34182938 <HAL_RCC_OscConfig+0x210>
3418308e:	e563      	b.n	34182b58 <HAL_RCC_OscConfig+0x430>
34183090:	2302      	movs	r3, #2
34183092:	e7f7      	b.n	34183084 <HAL_RCC_OscConfig+0x95c>
34183094:	2301      	movs	r3, #1
34183096:	e7f5      	b.n	34183084 <HAL_RCC_OscConfig+0x95c>

34183098 <HAL_RCC_GetCpuClockFreq>:
34183098:	4a22      	ldr	r2, [pc, #136]	@ (34183124 <HAL_RCC_GetCpuClockFreq+0x8c>)
3418309a:	6a13      	ldr	r3, [r2, #32]
3418309c:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341830a0:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341830a4:	d01e      	beq.n	341830e4 <HAL_RCC_GetCpuClockFreq+0x4c>
341830a6:	d805      	bhi.n	341830b4 <HAL_RCC_GetCpuClockFreq+0x1c>
341830a8:	b1f3      	cbz	r3, 341830e8 <HAL_RCC_GetCpuClockFreq+0x50>
341830aa:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341830ac:	059b      	lsls	r3, r3, #22
341830ae:	d523      	bpl.n	341830f8 <HAL_RCC_GetCpuClockFreq+0x60>
341830b0:	481d      	ldr	r0, [pc, #116]	@ (34183128 <HAL_RCC_GetCpuClockFreq+0x90>)
341830b2:	4770      	bx	lr
341830b4:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
341830b8:	d11c      	bne.n	341830f4 <HAL_RCC_GetCpuClockFreq+0x5c>
341830ba:	f8d2 00c4 	ldr.w	r0, [r2, #196]	@ 0xc4
341830be:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
341830c2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341830c6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341830ca:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341830ce:	b510      	push	{r4, lr}
341830d0:	f100 0401 	add.w	r4, r0, #1
341830d4:	d01a      	beq.n	3418310c <HAL_RCC_GetCpuClockFreq+0x74>
341830d6:	d811      	bhi.n	341830fc <HAL_RCC_GetCpuClockFreq+0x64>
341830d8:	b1fb      	cbz	r3, 3418311a <HAL_RCC_GetCpuClockFreq+0x82>
341830da:	f002 fae3 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
341830de:	fbb0 f0f4 	udiv	r0, r0, r4
341830e2:	bd10      	pop	{r4, pc}
341830e4:	4811      	ldr	r0, [pc, #68]	@ (3418312c <HAL_RCC_GetCpuClockFreq+0x94>)
341830e6:	4770      	bx	lr
341830e8:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341830ea:	4811      	ldr	r0, [pc, #68]	@ (34183130 <HAL_RCC_GetCpuClockFreq+0x98>)
341830ec:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341830f0:	40d8      	lsrs	r0, r3
341830f2:	4770      	bx	lr
341830f4:	2000      	movs	r0, #0
341830f6:	4770      	bx	lr
341830f8:	480e      	ldr	r0, [pc, #56]	@ (34183134 <HAL_RCC_GetCpuClockFreq+0x9c>)
341830fa:	4770      	bx	lr
341830fc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34183100:	d109      	bne.n	34183116 <HAL_RCC_GetCpuClockFreq+0x7e>
34183102:	f002 fc43 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34183106:	fbb0 f0f4 	udiv	r0, r0, r4
3418310a:	bd10      	pop	{r4, pc}
3418310c:	f002 fb84 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34183110:	fbb0 f0f4 	udiv	r0, r0, r4
34183114:	bd10      	pop	{r4, pc}
34183116:	2000      	movs	r0, #0
34183118:	bd10      	pop	{r4, pc}
3418311a:	f002 fa09 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
3418311e:	fbb0 f0f4 	udiv	r0, r0, r4
34183122:	bd10      	pop	{r4, pc}
34183124:	56028000 	.word	0x56028000
34183128:	00f42400 	.word	0x00f42400
3418312c:	02dc6c00 	.word	0x02dc6c00
34183130:	03d09000 	.word	0x03d09000
34183134:	003d0900 	.word	0x003d0900

34183138 <HAL_RCC_ClockConfig>:
34183138:	2800      	cmp	r0, #0
3418313a:	f000 811b 	beq.w	34183374 <HAL_RCC_ClockConfig+0x23c>
3418313e:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34183142:	6803      	ldr	r3, [r0, #0]
34183144:	4604      	mov	r4, r0
34183146:	f013 0108 	ands.w	r1, r3, #8
3418314a:	d00b      	beq.n	34183164 <HAL_RCC_ClockConfig+0x2c>
3418314c:	4896      	ldr	r0, [pc, #600]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
3418314e:	6925      	ldr	r5, [r4, #16]
34183150:	6a42      	ldr	r2, [r0, #36]	@ 0x24
34183152:	f002 0207 	and.w	r2, r2, #7
34183156:	4295      	cmp	r5, r2
34183158:	d904      	bls.n	34183164 <HAL_RCC_ClockConfig+0x2c>
3418315a:	6a42      	ldr	r2, [r0, #36]	@ 0x24
3418315c:	f022 0207 	bic.w	r2, r2, #7
34183160:	432a      	orrs	r2, r5
34183162:	6242      	str	r2, [r0, #36]	@ 0x24
34183164:	f013 0010 	ands.w	r0, r3, #16
34183168:	d00b      	beq.n	34183182 <HAL_RCC_ClockConfig+0x4a>
3418316a:	4d8f      	ldr	r5, [pc, #572]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
3418316c:	6966      	ldr	r6, [r4, #20]
3418316e:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
34183170:	f002 0270 	and.w	r2, r2, #112	@ 0x70
34183174:	4296      	cmp	r6, r2
34183176:	d904      	bls.n	34183182 <HAL_RCC_ClockConfig+0x4a>
34183178:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
3418317a:	f022 0270 	bic.w	r2, r2, #112	@ 0x70
3418317e:	4332      	orrs	r2, r6
34183180:	626a      	str	r2, [r5, #36]	@ 0x24
34183182:	f013 0520 	ands.w	r5, r3, #32
34183186:	d00b      	beq.n	341831a0 <HAL_RCC_ClockConfig+0x68>
34183188:	4e87      	ldr	r6, [pc, #540]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
3418318a:	69a7      	ldr	r7, [r4, #24]
3418318c:	6a72      	ldr	r2, [r6, #36]	@ 0x24
3418318e:	f402 42e0 	and.w	r2, r2, #28672	@ 0x7000
34183192:	4297      	cmp	r7, r2
34183194:	d904      	bls.n	341831a0 <HAL_RCC_ClockConfig+0x68>
34183196:	6a72      	ldr	r2, [r6, #36]	@ 0x24
34183198:	f422 42e0 	bic.w	r2, r2, #28672	@ 0x7000
3418319c:	433a      	orrs	r2, r7
3418319e:	6272      	str	r2, [r6, #36]	@ 0x24
341831a0:	f013 0640 	ands.w	r6, r3, #64	@ 0x40
341831a4:	d00d      	beq.n	341831c2 <HAL_RCC_ClockConfig+0x8a>
341831a6:	4f80      	ldr	r7, [pc, #512]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
341831a8:	f8d4 c01c 	ldr.w	ip, [r4, #28]
341831ac:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341831ae:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
341831b2:	4594      	cmp	ip, r2
341831b4:	d905      	bls.n	341831c2 <HAL_RCC_ClockConfig+0x8a>
341831b6:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341831b8:	f422 22e0 	bic.w	r2, r2, #458752	@ 0x70000
341831bc:	ea42 020c 	orr.w	r2, r2, ip
341831c0:	627a      	str	r2, [r7, #36]	@ 0x24
341831c2:	075f      	lsls	r7, r3, #29
341831c4:	d53e      	bpl.n	34183244 <HAL_RCC_ClockConfig+0x10c>
341831c6:	4f78      	ldr	r7, [pc, #480]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
341831c8:	f8d4 c00c 	ldr.w	ip, [r4, #12]
341831cc:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341831ce:	f402 02e0 	and.w	r2, r2, #7340032	@ 0x700000
341831d2:	4594      	cmp	ip, r2
341831d4:	d905      	bls.n	341831e2 <HAL_RCC_ClockConfig+0xaa>
341831d6:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341831d8:	f422 02e0 	bic.w	r2, r2, #7340032	@ 0x700000
341831dc:	ea42 020c 	orr.w	r2, r2, ip
341831e0:	627a      	str	r2, [r7, #36]	@ 0x24
341831e2:	07df      	lsls	r7, r3, #31
341831e4:	d46c      	bmi.n	341832c0 <HAL_RCC_ClockConfig+0x188>
341831e6:	079b      	lsls	r3, r3, #30
341831e8:	f140 80a2 	bpl.w	34183330 <HAL_RCC_ClockConfig+0x1f8>
341831ec:	68a6      	ldr	r6, [r4, #8]
341831ee:	f1b6 7f00 	cmp.w	r6, #33554432	@ 0x2000000
341831f2:	f000 80ac 	beq.w	3418334e <HAL_RCC_ClockConfig+0x216>
341831f6:	f1b6 7f40 	cmp.w	r6, #50331648	@ 0x3000000
341831fa:	f000 80db 	beq.w	341833b4 <HAL_RCC_ClockConfig+0x27c>
341831fe:	4b6a      	ldr	r3, [pc, #424]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
34183200:	685b      	ldr	r3, [r3, #4]
34183202:	2e00      	cmp	r6, #0
34183204:	f040 80b8 	bne.w	34183378 <HAL_RCC_ClockConfig+0x240>
34183208:	0718      	lsls	r0, r3, #28
3418320a:	f140 80a5 	bpl.w	34183358 <HAL_RCC_ClockConfig+0x220>
3418320e:	4d66      	ldr	r5, [pc, #408]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
34183210:	f241 3788 	movw	r7, #5000	@ 0x1388
34183214:	6a2b      	ldr	r3, [r5, #32]
34183216:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
3418321a:	4333      	orrs	r3, r6
3418321c:	622b      	str	r3, [r5, #32]
3418321e:	f7fe fe9f 	bl	34181f60 <HAL_GetTick>
34183222:	4606      	mov	r6, r0
34183224:	e005      	b.n	34183232 <HAL_RCC_ClockConfig+0xfa>
34183226:	f7fe fe9b 	bl	34181f60 <HAL_GetTick>
3418322a:	1b80      	subs	r0, r0, r6
3418322c:	42b8      	cmp	r0, r7
3418322e:	f200 8099 	bhi.w	34183364 <HAL_RCC_ClockConfig+0x22c>
34183232:	6a2b      	ldr	r3, [r5, #32]
34183234:	68a2      	ldr	r2, [r4, #8]
34183236:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418323a:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
3418323e:	d1f2      	bne.n	34183226 <HAL_RCC_ClockConfig+0xee>
34183240:	6823      	ldr	r3, [r4, #0]
34183242:	e06b      	b.n	3418331c <HAL_RCC_ClockConfig+0x1e4>
34183244:	07da      	lsls	r2, r3, #31
34183246:	d43b      	bmi.n	341832c0 <HAL_RCC_ClockConfig+0x188>
34183248:	079b      	lsls	r3, r3, #30
3418324a:	d4cf      	bmi.n	341831ec <HAL_RCC_ClockConfig+0xb4>
3418324c:	b159      	cbz	r1, 34183266 <HAL_RCC_ClockConfig+0x12e>
3418324e:	4a56      	ldr	r2, [pc, #344]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
34183250:	6921      	ldr	r1, [r4, #16]
34183252:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183254:	f003 0307 	and.w	r3, r3, #7
34183258:	4299      	cmp	r1, r3
3418325a:	d204      	bcs.n	34183266 <HAL_RCC_ClockConfig+0x12e>
3418325c:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418325e:	f023 0307 	bic.w	r3, r3, #7
34183262:	430b      	orrs	r3, r1
34183264:	6253      	str	r3, [r2, #36]	@ 0x24
34183266:	b158      	cbz	r0, 34183280 <HAL_RCC_ClockConfig+0x148>
34183268:	4a4f      	ldr	r2, [pc, #316]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
3418326a:	6961      	ldr	r1, [r4, #20]
3418326c:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418326e:	f003 0370 	and.w	r3, r3, #112	@ 0x70
34183272:	4299      	cmp	r1, r3
34183274:	d204      	bcs.n	34183280 <HAL_RCC_ClockConfig+0x148>
34183276:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183278:	f023 0370 	bic.w	r3, r3, #112	@ 0x70
3418327c:	430b      	orrs	r3, r1
3418327e:	6253      	str	r3, [r2, #36]	@ 0x24
34183280:	b15d      	cbz	r5, 3418329a <HAL_RCC_ClockConfig+0x162>
34183282:	4a49      	ldr	r2, [pc, #292]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
34183284:	69a1      	ldr	r1, [r4, #24]
34183286:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183288:	f403 43e0 	and.w	r3, r3, #28672	@ 0x7000
3418328c:	4299      	cmp	r1, r3
3418328e:	d204      	bcs.n	3418329a <HAL_RCC_ClockConfig+0x162>
34183290:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183292:	f423 43e0 	bic.w	r3, r3, #28672	@ 0x7000
34183296:	430b      	orrs	r3, r1
34183298:	6253      	str	r3, [r2, #36]	@ 0x24
3418329a:	b15e      	cbz	r6, 341832b4 <HAL_RCC_ClockConfig+0x17c>
3418329c:	4a42      	ldr	r2, [pc, #264]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
3418329e:	69e1      	ldr	r1, [r4, #28]
341832a0:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341832a2:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
341832a6:	4299      	cmp	r1, r3
341832a8:	d204      	bcs.n	341832b4 <HAL_RCC_ClockConfig+0x17c>
341832aa:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341832ac:	f423 23e0 	bic.w	r3, r3, #458752	@ 0x70000
341832b0:	430b      	orrs	r3, r1
341832b2:	6253      	str	r3, [r2, #36]	@ 0x24
341832b4:	4b3d      	ldr	r3, [pc, #244]	@ (341833ac <HAL_RCC_ClockConfig+0x274>)
341832b6:	6818      	ldr	r0, [r3, #0]
341832b8:	e8bd 43f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
341832bc:	f7fe be0c 	b.w	34181ed8 <HAL_InitTick>
341832c0:	6866      	ldr	r6, [r4, #4]
341832c2:	f5b6 3f00 	cmp.w	r6, #131072	@ 0x20000
341832c6:	d050      	beq.n	3418336a <HAL_RCC_ClockConfig+0x232>
341832c8:	f5b6 3f40 	cmp.w	r6, #196608	@ 0x30000
341832cc:	d057      	beq.n	3418337e <HAL_RCC_ClockConfig+0x246>
341832ce:	4b36      	ldr	r3, [pc, #216]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
341832d0:	f5b6 3f80 	cmp.w	r6, #65536	@ 0x10000
341832d4:	685b      	ldr	r3, [r3, #4]
341832d6:	d042      	beq.n	3418335e <HAL_RCC_ClockConfig+0x226>
341832d8:	071f      	lsls	r7, r3, #28
341832da:	d53d      	bpl.n	34183358 <HAL_RCC_ClockConfig+0x220>
341832dc:	4d32      	ldr	r5, [pc, #200]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
341832de:	f241 3788 	movw	r7, #5000	@ 0x1388
341832e2:	6a2b      	ldr	r3, [r5, #32]
341832e4:	f423 3340 	bic.w	r3, r3, #196608	@ 0x30000
341832e8:	4333      	orrs	r3, r6
341832ea:	622b      	str	r3, [r5, #32]
341832ec:	f7fe fe38 	bl	34181f60 <HAL_GetTick>
341832f0:	4606      	mov	r6, r0
341832f2:	e004      	b.n	341832fe <HAL_RCC_ClockConfig+0x1c6>
341832f4:	f7fe fe34 	bl	34181f60 <HAL_GetTick>
341832f8:	1b80      	subs	r0, r0, r6
341832fa:	42b8      	cmp	r0, r7
341832fc:	d832      	bhi.n	34183364 <HAL_RCC_ClockConfig+0x22c>
341832fe:	6a2b      	ldr	r3, [r5, #32]
34183300:	6862      	ldr	r2, [r4, #4]
34183302:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34183306:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
3418330a:	d1f3      	bne.n	341832f4 <HAL_RCC_ClockConfig+0x1bc>
3418330c:	f7ff fec4 	bl	34183098 <HAL_RCC_GetCpuClockFreq>
34183310:	6823      	ldr	r3, [r4, #0]
34183312:	4a27      	ldr	r2, [pc, #156]	@ (341833b0 <HAL_RCC_ClockConfig+0x278>)
34183314:	079e      	lsls	r6, r3, #30
34183316:	6010      	str	r0, [r2, #0]
34183318:	f53f af68 	bmi.w	341831ec <HAL_RCC_ClockConfig+0xb4>
3418331c:	075a      	lsls	r2, r3, #29
3418331e:	f003 0108 	and.w	r1, r3, #8
34183322:	f003 0010 	and.w	r0, r3, #16
34183326:	f003 0520 	and.w	r5, r3, #32
3418332a:	f003 0640 	and.w	r6, r3, #64	@ 0x40
3418332e:	d58d      	bpl.n	3418324c <HAL_RCC_ClockConfig+0x114>
34183330:	4a1d      	ldr	r2, [pc, #116]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
34183332:	68e7      	ldr	r7, [r4, #12]
34183334:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183336:	f403 03e0 	and.w	r3, r3, #7340032	@ 0x700000
3418333a:	429f      	cmp	r7, r3
3418333c:	d286      	bcs.n	3418324c <HAL_RCC_ClockConfig+0x114>
3418333e:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183340:	f423 03e0 	bic.w	r3, r3, #7340032	@ 0x700000
34183344:	433b      	orrs	r3, r7
34183346:	6253      	str	r3, [r2, #36]	@ 0x24
34183348:	2900      	cmp	r1, #0
3418334a:	d08c      	beq.n	34183266 <HAL_RCC_ClockConfig+0x12e>
3418334c:	e77f      	b.n	3418324e <HAL_RCC_ClockConfig+0x116>
3418334e:	4b16      	ldr	r3, [pc, #88]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
34183350:	685b      	ldr	r3, [r3, #4]
34183352:	06dd      	lsls	r5, r3, #27
34183354:	f53f af5b 	bmi.w	3418320e <HAL_RCC_ClockConfig+0xd6>
34183358:	2001      	movs	r0, #1
3418335a:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418335e:	075b      	lsls	r3, r3, #29
34183360:	d4bc      	bmi.n	341832dc <HAL_RCC_ClockConfig+0x1a4>
34183362:	e7f9      	b.n	34183358 <HAL_RCC_ClockConfig+0x220>
34183364:	2003      	movs	r0, #3
34183366:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418336a:	4b0f      	ldr	r3, [pc, #60]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
3418336c:	685b      	ldr	r3, [r3, #4]
3418336e:	06da      	lsls	r2, r3, #27
34183370:	d4b4      	bmi.n	341832dc <HAL_RCC_ClockConfig+0x1a4>
34183372:	e7f1      	b.n	34183358 <HAL_RCC_ClockConfig+0x220>
34183374:	2001      	movs	r0, #1
34183376:	4770      	bx	lr
34183378:	0759      	lsls	r1, r3, #29
3418337a:	d5ed      	bpl.n	34183358 <HAL_RCC_ClockConfig+0x220>
3418337c:	e747      	b.n	3418320e <HAL_RCC_ClockConfig+0xd6>
3418337e:	4f0a      	ldr	r7, [pc, #40]	@ (341833a8 <HAL_RCC_ClockConfig+0x270>)
34183380:	6a25      	ldr	r5, [r4, #32]
34183382:	f8d7 00c4 	ldr.w	r0, [r7, #196]	@ 0xc4
34183386:	4629      	mov	r1, r5
34183388:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
3418338c:	f7ff f888 	bl	341824a0 <RCC_IC_CheckPLLSources>
34183390:	2801      	cmp	r0, #1
34183392:	d1e1      	bne.n	34183358 <HAL_RCC_ClockConfig+0x220>
34183394:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34183396:	3b01      	subs	r3, #1
34183398:	ea45 4503 	orr.w	r5, r5, r3, lsl #16
3418339c:	f8c7 50c4 	str.w	r5, [r7, #196]	@ 0xc4
341833a0:	f8c7 0a40 	str.w	r0, [r7, #2624]	@ 0xa40
341833a4:	e79a      	b.n	341832dc <HAL_RCC_ClockConfig+0x1a4>
341833a6:	bf00      	nop
341833a8:	56028000 	.word	0x56028000
341833ac:	341c7804 	.word	0x341c7804
341833b0:	341c7808 	.word	0x341c7808
341833b4:	4d1b      	ldr	r5, [pc, #108]	@ (34183424 <HAL_RCC_ClockConfig+0x2ec>)
341833b6:	6aa7      	ldr	r7, [r4, #40]	@ 0x28
341833b8:	f8d5 00c8 	ldr.w	r0, [r5, #200]	@ 0xc8
341833bc:	4639      	mov	r1, r7
341833be:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
341833c2:	f7ff f86d 	bl	341824a0 <RCC_IC_CheckPLLSources>
341833c6:	2801      	cmp	r0, #1
341833c8:	d1c6      	bne.n	34183358 <HAL_RCC_ClockConfig+0x220>
341833ca:	f8d5 00d8 	ldr.w	r0, [r5, #216]	@ 0xd8
341833ce:	f8d4 8030 	ldr.w	r8, [r4, #48]	@ 0x30
341833d2:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
341833d6:	4641      	mov	r1, r8
341833d8:	f7ff f862 	bl	341824a0 <RCC_IC_CheckPLLSources>
341833dc:	2801      	cmp	r0, #1
341833de:	d1bb      	bne.n	34183358 <HAL_RCC_ClockConfig+0x220>
341833e0:	f8d5 00ec 	ldr.w	r0, [r5, #236]	@ 0xec
341833e4:	f8d4 9038 	ldr.w	r9, [r4, #56]	@ 0x38
341833e8:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
341833ec:	4649      	mov	r1, r9
341833ee:	f7ff f857 	bl	341824a0 <RCC_IC_CheckPLLSources>
341833f2:	2801      	cmp	r0, #1
341833f4:	d1b0      	bne.n	34183358 <HAL_RCC_ClockConfig+0x220>
341833f6:	f240 4222 	movw	r2, #1058	@ 0x422
341833fa:	6ae3      	ldr	r3, [r4, #44]	@ 0x2c
341833fc:	3b01      	subs	r3, #1
341833fe:	ea47 4703 	orr.w	r7, r7, r3, lsl #16
34183402:	f8c5 70c8 	str.w	r7, [r5, #200]	@ 0xc8
34183406:	6b63      	ldr	r3, [r4, #52]	@ 0x34
34183408:	3b01      	subs	r3, #1
3418340a:	ea48 4303 	orr.w	r3, r8, r3, lsl #16
3418340e:	f8c5 30d8 	str.w	r3, [r5, #216]	@ 0xd8
34183412:	6be3      	ldr	r3, [r4, #60]	@ 0x3c
34183414:	3b01      	subs	r3, #1
34183416:	ea49 4303 	orr.w	r3, r9, r3, lsl #16
3418341a:	f8c5 30ec 	str.w	r3, [r5, #236]	@ 0xec
3418341e:	f8c5 2a40 	str.w	r2, [r5, #2624]	@ 0xa40
34183422:	e6f4      	b.n	3418320e <HAL_RCC_ClockConfig+0xd6>
34183424:	56028000 	.word	0x56028000

34183428 <HAL_RCC_GetSysClockFreq>:
34183428:	4a22      	ldr	r2, [pc, #136]	@ (341834b4 <HAL_RCC_GetSysClockFreq+0x8c>)
3418342a:	f8d2 10c8 	ldr.w	r1, [r2, #200]	@ 0xc8
3418342e:	f8d2 00c8 	ldr.w	r0, [r2, #200]	@ 0xc8
34183432:	6a13      	ldr	r3, [r2, #32]
34183434:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34183438:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418343c:	d01a      	beq.n	34183474 <HAL_RCC_GetSysClockFreq+0x4c>
3418343e:	d805      	bhi.n	3418344c <HAL_RCC_GetSysClockFreq+0x24>
34183440:	b1d3      	cbz	r3, 34183478 <HAL_RCC_GetSysClockFreq+0x50>
34183442:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34183444:	059b      	lsls	r3, r3, #22
34183446:	d51f      	bpl.n	34183488 <HAL_RCC_GetSysClockFreq+0x60>
34183448:	481b      	ldr	r0, [pc, #108]	@ (341834b8 <HAL_RCC_GetSysClockFreq+0x90>)
3418344a:	4770      	bx	lr
3418344c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34183450:	d118      	bne.n	34183484 <HAL_RCC_GetSysClockFreq+0x5c>
34183452:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34183456:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418345a:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
3418345e:	b510      	push	{r4, lr}
34183460:	f100 0401 	add.w	r4, r0, #1
34183464:	d01a      	beq.n	3418349c <HAL_RCC_GetSysClockFreq+0x74>
34183466:	d811      	bhi.n	3418348c <HAL_RCC_GetSysClockFreq+0x64>
34183468:	b1f9      	cbz	r1, 341834aa <HAL_RCC_GetSysClockFreq+0x82>
3418346a:	f002 f91b 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
3418346e:	fbb0 f0f4 	udiv	r0, r0, r4
34183472:	bd10      	pop	{r4, pc}
34183474:	4811      	ldr	r0, [pc, #68]	@ (341834bc <HAL_RCC_GetSysClockFreq+0x94>)
34183476:	4770      	bx	lr
34183478:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418347a:	4811      	ldr	r0, [pc, #68]	@ (341834c0 <HAL_RCC_GetSysClockFreq+0x98>)
3418347c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34183480:	40d8      	lsrs	r0, r3
34183482:	4770      	bx	lr
34183484:	2000      	movs	r0, #0
34183486:	4770      	bx	lr
34183488:	480e      	ldr	r0, [pc, #56]	@ (341834c4 <HAL_RCC_GetSysClockFreq+0x9c>)
3418348a:	4770      	bx	lr
3418348c:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34183490:	d109      	bne.n	341834a6 <HAL_RCC_GetSysClockFreq+0x7e>
34183492:	f002 fa7b 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34183496:	fbb0 f0f4 	udiv	r0, r0, r4
3418349a:	bd10      	pop	{r4, pc}
3418349c:	f002 f9bc 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
341834a0:	fbb0 f0f4 	udiv	r0, r0, r4
341834a4:	bd10      	pop	{r4, pc}
341834a6:	2000      	movs	r0, #0
341834a8:	bd10      	pop	{r4, pc}
341834aa:	f002 f841 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
341834ae:	fbb0 f0f4 	udiv	r0, r0, r4
341834b2:	bd10      	pop	{r4, pc}
341834b4:	56028000 	.word	0x56028000
341834b8:	00f42400 	.word	0x00f42400
341834bc:	02dc6c00 	.word	0x02dc6c00
341834c0:	03d09000 	.word	0x03d09000
341834c4:	003d0900 	.word	0x003d0900

341834c8 <HAL_RCC_GetClockConfig>:
341834c8:	227f      	movs	r2, #127	@ 0x7f
341834ca:	4b25      	ldr	r3, [pc, #148]	@ (34183560 <HAL_RCC_GetClockConfig+0x98>)
341834cc:	b410      	push	{r4}
341834ce:	6002      	str	r2, [r0, #0]
341834d0:	6a1a      	ldr	r2, [r3, #32]
341834d2:	ed9f 4b1f 	vldr	d4, [pc, #124]	@ 34183550 <HAL_RCC_GetClockConfig+0x88>
341834d6:	ed9f 5b20 	vldr	d5, [pc, #128]	@ 34183558 <HAL_RCC_GetClockConfig+0x90>
341834da:	0912      	lsrs	r2, r2, #4
341834dc:	f402 3440 	and.w	r4, r2, #196608	@ 0x30000
341834e0:	f002 7240 	and.w	r2, r2, #50331648	@ 0x3000000
341834e4:	e9c0 4201 	strd	r4, r2, [r0, #4]
341834e8:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341834ea:	f85d 4b04 	ldr.w	r4, [sp], #4
341834ee:	eea6 2b10 	vdup.32	q3, r2
341834f2:	ef06 6154 	vand	q3, q3, q2
341834f6:	ed80 7f03 	vstrw.32	q3, [r0, #12]
341834fa:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
341834fe:	61c2      	str	r2, [r0, #28]
34183500:	f8d3 20c4 	ldr.w	r2, [r3, #196]	@ 0xc4
34183504:	f3c2 4107 	ubfx	r1, r2, #16, #8
34183508:	3101      	adds	r1, #1
3418350a:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
3418350e:	e9c0 2108 	strd	r2, r1, [r0, #32]
34183512:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34183516:	f3c2 4107 	ubfx	r1, r2, #16, #8
3418351a:	3101      	adds	r1, #1
3418351c:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34183520:	e9c0 210a 	strd	r2, r1, [r0, #40]	@ 0x28
34183524:	f8d3 20d8 	ldr.w	r2, [r3, #216]	@ 0xd8
34183528:	f3c2 4107 	ubfx	r1, r2, #16, #8
3418352c:	3101      	adds	r1, #1
3418352e:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34183532:	e9c0 210c 	strd	r2, r1, [r0, #48]	@ 0x30
34183536:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
3418353a:	f3c3 4207 	ubfx	r2, r3, #16, #8
3418353e:	3201      	adds	r2, #1
34183540:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34183544:	e9c0 320e 	strd	r3, r2, [r0, #56]	@ 0x38
34183548:	4770      	bx	lr
3418354a:	bf00      	nop
3418354c:	f3af 8000 	nop.w
34183550:	00700000 	.word	0x00700000
34183554:	00000007 	.word	0x00000007
34183558:	00000070 	.word	0x00000070
3418355c:	00007000 	.word	0x00007000
34183560:	56028000 	.word	0x56028000

34183564 <HAL_RCCEx_PeriphCLKConfig>:
34183564:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
34183568:	e9d0 3200 	ldrd	r3, r2, [r0]
3418356c:	011e      	lsls	r6, r3, #4
3418356e:	4604      	mov	r4, r0
34183570:	f003 6800 	and.w	r8, r3, #134217728	@ 0x8000000
34183574:	d51c      	bpl.n	341835b0 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34183576:	4915      	ldr	r1, [pc, #84]	@ (341835cc <HAL_RCCEx_PeriphCLKConfig+0x68>)
34183578:	f8d0 0188 	ldr.w	r0, [r0, #392]	@ 0x188
3418357c:	f8d1 115c 	ldr.w	r1, [r1, #348]	@ 0x15c
34183580:	f411 7140 	ands.w	r1, r1, #768	@ 0x300
34183584:	f040 879d 	bne.w	341844c2 <HAL_RCCEx_PeriphCLKConfig+0xf5e>
34183588:	f5b0 7f80 	cmp.w	r0, #256	@ 0x100
3418358c:	f001 87b3 	beq.w	341854f6 <HAL_RCCEx_PeriphCLKConfig+0x1f92>
34183590:	f400 7640 	and.w	r6, r0, #768	@ 0x300
34183594:	f5b6 7f40 	cmp.w	r6, #768	@ 0x300
34183598:	f001 80cc 	beq.w	34184734 <HAL_RCCEx_PeriphCLKConfig+0x11d0>
3418359c:	f04f 0800 	mov.w	r8, #0
341835a0:	4d0a      	ldr	r5, [pc, #40]	@ (341835cc <HAL_RCCEx_PeriphCLKConfig+0x68>)
341835a2:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
341835a6:	f421 7140 	bic.w	r1, r1, #768	@ 0x300
341835aa:	4331      	orrs	r1, r6
341835ac:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
341835b0:	0759      	lsls	r1, r3, #29
341835b2:	d528      	bpl.n	34183606 <HAL_RCCEx_PeriphCLKConfig+0xa2>
341835b4:	f8d4 60b8 	ldr.w	r6, [r4, #184]	@ 0xb8
341835b8:	1ef1      	subs	r1, r6, #3
341835ba:	2904      	cmp	r1, #4
341835bc:	d81b      	bhi.n	341835f6 <HAL_RCCEx_PeriphCLKConfig+0x92>
341835be:	e8df f011 	tbh	[pc, r1, lsl #1]
341835c2:	07d3      	.short	0x07d3
341835c4:	07920007 	.word	0x07920007
341835c8:	07bc07a7 	.word	0x07bc07a7
341835cc:	56028000 	.word	0x56028000
341835d0:	f04f 0c10 	mov.w	ip, #16
341835d4:	4dbe      	ldr	r5, [pc, #760]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341835d6:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
341835d8:	f8d5 10d4 	ldr.w	r1, [r5, #212]	@ 0xd4
341835dc:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
341835de:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341835e2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341835e6:	3f01      	subs	r7, #1
341835e8:	4301      	orrs	r1, r0
341835ea:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341835ee:	f8c5 10d4 	str.w	r1, [r5, #212]	@ 0xd4
341835f2:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
341835f6:	4db6      	ldr	r5, [pc, #728]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341835f8:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
341835fc:	f021 0107 	bic.w	r1, r1, #7
34183600:	4331      	orrs	r1, r6
34183602:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34183606:	0257      	lsls	r7, r2, #9
34183608:	d51e      	bpl.n	34183648 <HAL_RCCEx_PeriphCLKConfig+0xe4>
3418360a:	f8d4 10ac 	ldr.w	r1, [r4, #172]	@ 0xac
3418360e:	4db1      	ldr	r5, [pc, #708]	@ (341838d4 <HAL_RCCEx_PeriphCLKConfig+0x370>)
34183610:	42a9      	cmp	r1, r5
34183612:	f001 813f 	beq.w	34184894 <HAL_RCCEx_PeriphCLKConfig+0x1330>
34183616:	4db0      	ldr	r5, [pc, #704]	@ (341838d8 <HAL_RCCEx_PeriphCLKConfig+0x374>)
34183618:	42a9      	cmp	r1, r5
3418361a:	f001 8684 	beq.w	34185326 <HAL_RCCEx_PeriphCLKConfig+0x1dc2>
3418361e:	4daf      	ldr	r5, [pc, #700]	@ (341838dc <HAL_RCCEx_PeriphCLKConfig+0x378>)
34183620:	42a9      	cmp	r1, r5
34183622:	f000 87e8 	beq.w	341845f6 <HAL_RCCEx_PeriphCLKConfig+0x1092>
34183626:	4eae      	ldr	r6, [pc, #696]	@ (341838e0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34183628:	b2cf      	uxtb	r7, r1
3418362a:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418362e:	59bd      	ldr	r5, [r7, r6]
34183630:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183634:	fa0c fc0e 	lsl.w	ip, ip, lr
34183638:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418363c:	ea25 050c 	bic.w	r5, r5, ip
34183640:	fa01 f10e 	lsl.w	r1, r1, lr
34183644:	4329      	orrs	r1, r5
34183646:	51b9      	str	r1, [r7, r6]
34183648:	0216      	lsls	r6, r2, #8
3418364a:	d51e      	bpl.n	3418368a <HAL_RCCEx_PeriphCLKConfig+0x126>
3418364c:	f8d4 10b0 	ldr.w	r1, [r4, #176]	@ 0xb0
34183650:	4da4      	ldr	r5, [pc, #656]	@ (341838e4 <HAL_RCCEx_PeriphCLKConfig+0x380>)
34183652:	42a9      	cmp	r1, r5
34183654:	f001 8133 	beq.w	341848be <HAL_RCCEx_PeriphCLKConfig+0x135a>
34183658:	4da3      	ldr	r5, [pc, #652]	@ (341838e8 <HAL_RCCEx_PeriphCLKConfig+0x384>)
3418365a:	42a9      	cmp	r1, r5
3418365c:	f001 8678 	beq.w	34185350 <HAL_RCCEx_PeriphCLKConfig+0x1dec>
34183660:	4da2      	ldr	r5, [pc, #648]	@ (341838ec <HAL_RCCEx_PeriphCLKConfig+0x388>)
34183662:	42a9      	cmp	r1, r5
34183664:	f000 87cd 	beq.w	34184602 <HAL_RCCEx_PeriphCLKConfig+0x109e>
34183668:	4e9d      	ldr	r6, [pc, #628]	@ (341838e0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
3418366a:	b2cf      	uxtb	r7, r1
3418366c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183670:	59bd      	ldr	r5, [r7, r6]
34183672:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183676:	fa0c fc0e 	lsl.w	ip, ip, lr
3418367a:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418367e:	ea25 050c 	bic.w	r5, r5, ip
34183682:	fa01 f10e 	lsl.w	r1, r1, lr
34183686:	4329      	orrs	r1, r5
34183688:	51b9      	str	r1, [r7, r6]
3418368a:	01d5      	lsls	r5, r2, #7
3418368c:	d51e      	bpl.n	341836cc <HAL_RCCEx_PeriphCLKConfig+0x168>
3418368e:	f8d4 10b4 	ldr.w	r1, [r4, #180]	@ 0xb4
34183692:	4d97      	ldr	r5, [pc, #604]	@ (341838f0 <HAL_RCCEx_PeriphCLKConfig+0x38c>)
34183694:	42a9      	cmp	r1, r5
34183696:	f001 8165 	beq.w	34184964 <HAL_RCCEx_PeriphCLKConfig+0x1400>
3418369a:	4d96      	ldr	r5, [pc, #600]	@ (341838f4 <HAL_RCCEx_PeriphCLKConfig+0x390>)
3418369c:	42a9      	cmp	r1, r5
3418369e:	f001 862d 	beq.w	341852fc <HAL_RCCEx_PeriphCLKConfig+0x1d98>
341836a2:	4d95      	ldr	r5, [pc, #596]	@ (341838f8 <HAL_RCCEx_PeriphCLKConfig+0x394>)
341836a4:	42a9      	cmp	r1, r5
341836a6:	f000 8794 	beq.w	341845d2 <HAL_RCCEx_PeriphCLKConfig+0x106e>
341836aa:	4e8d      	ldr	r6, [pc, #564]	@ (341838e0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
341836ac:	b2cf      	uxtb	r7, r1
341836ae:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341836b2:	59bd      	ldr	r5, [r7, r6]
341836b4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341836b8:	fa0c fc0e 	lsl.w	ip, ip, lr
341836bc:	f3c1 4107 	ubfx	r1, r1, #16, #8
341836c0:	ea25 050c 	bic.w	r5, r5, ip
341836c4:	fa01 f10e 	lsl.w	r1, r1, lr
341836c8:	4329      	orrs	r1, r5
341836ca:	51b9      	str	r1, [r7, r6]
341836cc:	0518      	lsls	r0, r3, #20
341836ce:	d512      	bpl.n	341836f6 <HAL_RCCEx_PeriphCLKConfig+0x192>
341836d0:	f8d4 50a8 	ldr.w	r5, [r4, #168]	@ 0xa8
341836d4:	2d20      	cmp	r5, #32
341836d6:	f001 825b 	beq.w	34184b90 <HAL_RCCEx_PeriphCLKConfig+0x162c>
341836da:	2d30      	cmp	r5, #48	@ 0x30
341836dc:	f001 84a6 	beq.w	3418502c <HAL_RCCEx_PeriphCLKConfig+0x1ac8>
341836e0:	2d10      	cmp	r5, #16
341836e2:	f000 87a0 	beq.w	34184626 <HAL_RCCEx_PeriphCLKConfig+0x10c2>
341836e6:	4e7a      	ldr	r6, [pc, #488]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341836e8:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
341836ec:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
341836f0:	4329      	orrs	r1, r5
341836f2:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
341836f6:	0059      	lsls	r1, r3, #1
341836f8:	d51e      	bpl.n	34183738 <HAL_RCCEx_PeriphCLKConfig+0x1d4>
341836fa:	f8d4 112c 	ldr.w	r1, [r4, #300]	@ 0x12c
341836fe:	4d7f      	ldr	r5, [pc, #508]	@ (341838fc <HAL_RCCEx_PeriphCLKConfig+0x398>)
34183700:	42a9      	cmp	r1, r5
34183702:	f001 811a 	beq.w	3418493a <HAL_RCCEx_PeriphCLKConfig+0x13d6>
34183706:	4d7e      	ldr	r5, [pc, #504]	@ (34183900 <HAL_RCCEx_PeriphCLKConfig+0x39c>)
34183708:	42a9      	cmp	r1, r5
3418370a:	f001 85e2 	beq.w	341852d2 <HAL_RCCEx_PeriphCLKConfig+0x1d6e>
3418370e:	4d7d      	ldr	r5, [pc, #500]	@ (34183904 <HAL_RCCEx_PeriphCLKConfig+0x3a0>)
34183710:	42a9      	cmp	r1, r5
34183712:	f000 8758 	beq.w	341845c6 <HAL_RCCEx_PeriphCLKConfig+0x1062>
34183716:	4e72      	ldr	r6, [pc, #456]	@ (341838e0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34183718:	b2cf      	uxtb	r7, r1
3418371a:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418371e:	59bd      	ldr	r5, [r7, r6]
34183720:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183724:	fa0c fc0e 	lsl.w	ip, ip, lr
34183728:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418372c:	ea25 050c 	bic.w	r5, r5, ip
34183730:	fa01 f10e 	lsl.w	r1, r1, lr
34183734:	4329      	orrs	r1, r5
34183736:	51b9      	str	r1, [r7, r6]
34183738:	2b00      	cmp	r3, #0
3418373a:	da1e      	bge.n	3418377a <HAL_RCCEx_PeriphCLKConfig+0x216>
3418373c:	f8d4 1130 	ldr.w	r1, [r4, #304]	@ 0x130
34183740:	4d71      	ldr	r5, [pc, #452]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x3a4>)
34183742:	42a9      	cmp	r1, r5
34183744:	f001 807c 	beq.w	34184840 <HAL_RCCEx_PeriphCLKConfig+0x12dc>
34183748:	4d70      	ldr	r5, [pc, #448]	@ (3418390c <HAL_RCCEx_PeriphCLKConfig+0x3a8>)
3418374a:	42a9      	cmp	r1, r5
3418374c:	f001 867d 	beq.w	3418544a <HAL_RCCEx_PeriphCLKConfig+0x1ee6>
34183750:	4d6f      	ldr	r5, [pc, #444]	@ (34183910 <HAL_RCCEx_PeriphCLKConfig+0x3ac>)
34183752:	42a9      	cmp	r1, r5
34183754:	f000 875b 	beq.w	3418460e <HAL_RCCEx_PeriphCLKConfig+0x10aa>
34183758:	4e61      	ldr	r6, [pc, #388]	@ (341838e0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
3418375a:	b2cf      	uxtb	r7, r1
3418375c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183760:	59bd      	ldr	r5, [r7, r6]
34183762:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183766:	fa0c fc0e 	lsl.w	ip, ip, lr
3418376a:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418376e:	ea25 050c 	bic.w	r5, r5, ip
34183772:	fa01 f10e 	lsl.w	r1, r1, lr
34183776:	4329      	orrs	r1, r5
34183778:	51b9      	str	r1, [r7, r6]
3418377a:	07df      	lsls	r7, r3, #31
3418377c:	d51a      	bpl.n	341837b4 <HAL_RCCEx_PeriphCLKConfig+0x250>
3418377e:	f8d4 50bc 	ldr.w	r5, [r4, #188]	@ 0xbc
34183782:	2d20      	cmp	r5, #32
34183784:	f001 8230 	beq.w	34184be8 <HAL_RCCEx_PeriphCLKConfig+0x1684>
34183788:	2d30      	cmp	r5, #48	@ 0x30
3418378a:	f001 84a3 	beq.w	341850d4 <HAL_RCCEx_PeriphCLKConfig+0x1b70>
3418378e:	2d10      	cmp	r5, #16
34183790:	f000 8725 	beq.w	341845de <HAL_RCCEx_PeriphCLKConfig+0x107a>
34183794:	f8d4 10c0 	ldr.w	r1, [r4, #192]	@ 0xc0
34183798:	4e4d      	ldr	r6, [pc, #308]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
3418379a:	f101 3cff 	add.w	ip, r1, #4294967295	@ 0xffffffff
3418379e:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
341837a2:	f421 417f 	bic.w	r1, r1, #65280	@ 0xff00
341837a6:	f021 0170 	bic.w	r1, r1, #112	@ 0x70
341837aa:	4329      	orrs	r1, r5
341837ac:	ea41 210c 	orr.w	r1, r1, ip, lsl #8
341837b0:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
341837b4:	079e      	lsls	r6, r3, #30
341837b6:	d512      	bpl.n	341837de <HAL_RCCEx_PeriphCLKConfig+0x27a>
341837b8:	f8d4 50c4 	ldr.w	r5, [r4, #196]	@ 0xc4
341837bc:	2d02      	cmp	r5, #2
341837be:	f001 81bd 	beq.w	34184b3c <HAL_RCCEx_PeriphCLKConfig+0x15d8>
341837c2:	2d03      	cmp	r5, #3
341837c4:	f001 8447 	beq.w	34185056 <HAL_RCCEx_PeriphCLKConfig+0x1af2>
341837c8:	2d01      	cmp	r5, #1
341837ca:	f000 8732 	beq.w	34184632 <HAL_RCCEx_PeriphCLKConfig+0x10ce>
341837ce:	4e40      	ldr	r6, [pc, #256]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341837d0:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
341837d4:	f021 0107 	bic.w	r1, r1, #7
341837d8:	4329      	orrs	r1, r5
341837da:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
341837de:	071d      	lsls	r5, r3, #28
341837e0:	d515      	bpl.n	3418380e <HAL_RCCEx_PeriphCLKConfig+0x2aa>
341837e2:	f44f 3700 	mov.w	r7, #131072	@ 0x20000
341837e6:	4d3a      	ldr	r5, [pc, #232]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341837e8:	f8d4 6094 	ldr.w	r6, [r4, #148]	@ 0x94
341837ec:	f8d5 1108 	ldr.w	r1, [r5, #264]	@ 0x108
341837f0:	f106 3cff 	add.w	ip, r6, #4294967295	@ 0xffffffff
341837f4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341837f8:	f8d4 6090 	ldr.w	r6, [r4, #144]	@ 0x90
341837fc:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183800:	4331      	orrs	r1, r6
34183802:	ea41 410c 	orr.w	r1, r1, ip, lsl #16
34183806:	f8c5 1108 	str.w	r1, [r5, #264]	@ 0x108
3418380a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418380e:	06d8      	lsls	r0, r3, #27
34183810:	d514      	bpl.n	3418383c <HAL_RCCEx_PeriphCLKConfig+0x2d8>
34183812:	f8d4 50c8 	ldr.w	r5, [r4, #200]	@ 0xc8
34183816:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
3418381a:	f001 80cd 	beq.w	341849b8 <HAL_RCCEx_PeriphCLKConfig+0x1454>
3418381e:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
34183822:	d103      	bne.n	3418382c <HAL_RCCEx_PeriphCLKConfig+0x2c8>
34183824:	2640      	movs	r6, #64	@ 0x40
34183826:	492a      	ldr	r1, [pc, #168]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183828:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418382c:	4e28      	ldr	r6, [pc, #160]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
3418382e:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34183832:	f421 1140 	bic.w	r1, r1, #3145728	@ 0x300000
34183836:	4329      	orrs	r1, r5
34183838:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
3418383c:	0699      	lsls	r1, r3, #26
3418383e:	d514      	bpl.n	3418386a <HAL_RCCEx_PeriphCLKConfig+0x306>
34183840:	f8d4 50cc 	ldr.w	r5, [r4, #204]	@ 0xcc
34183844:	f5b5 5f00 	cmp.w	r5, #8192	@ 0x2000
34183848:	f001 80a1 	beq.w	3418498e <HAL_RCCEx_PeriphCLKConfig+0x142a>
3418384c:	f5b5 5f80 	cmp.w	r5, #4096	@ 0x1000
34183850:	d103      	bne.n	3418385a <HAL_RCCEx_PeriphCLKConfig+0x2f6>
34183852:	2640      	movs	r6, #64	@ 0x40
34183854:	491e      	ldr	r1, [pc, #120]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183856:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418385a:	4e1d      	ldr	r6, [pc, #116]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
3418385c:	f8d6 1148 	ldr.w	r1, [r6, #328]	@ 0x148
34183860:	f421 5140 	bic.w	r1, r1, #12288	@ 0x3000
34183864:	4329      	orrs	r1, r5
34183866:	f8c6 1148 	str.w	r1, [r6, #328]	@ 0x148
3418386a:	065f      	lsls	r7, r3, #25
3418386c:	d509      	bpl.n	34183882 <HAL_RCCEx_PeriphCLKConfig+0x31e>
3418386e:	4d18      	ldr	r5, [pc, #96]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183870:	f8d4 60d0 	ldr.w	r6, [r4, #208]	@ 0xd0
34183874:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183878:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
3418387c:	4331      	orrs	r1, r6
3418387e:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34183882:	061e      	lsls	r6, r3, #24
34183884:	d509      	bpl.n	3418389a <HAL_RCCEx_PeriphCLKConfig+0x336>
34183886:	4d12      	ldr	r5, [pc, #72]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183888:	f8d4 60d4 	ldr.w	r6, [r4, #212]	@ 0xd4
3418388c:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183890:	f421 1180 	bic.w	r1, r1, #1048576	@ 0x100000
34183894:	4331      	orrs	r1, r6
34183896:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
3418389a:	05dd      	lsls	r5, r3, #23
3418389c:	d509      	bpl.n	341838b2 <HAL_RCCEx_PeriphCLKConfig+0x34e>
3418389e:	4d0c      	ldr	r5, [pc, #48]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341838a0:	f8d4 60d8 	ldr.w	r6, [r4, #216]	@ 0xd8
341838a4:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
341838a8:	f021 7180 	bic.w	r1, r1, #16777216	@ 0x1000000
341838ac:	4331      	orrs	r1, r6
341838ae:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
341838b2:	0598      	lsls	r0, r3, #22
341838b4:	d53b      	bpl.n	3418392e <HAL_RCCEx_PeriphCLKConfig+0x3ca>
341838b6:	f8d4 60dc 	ldr.w	r6, [r4, #220]	@ 0xdc
341838ba:	2e02      	cmp	r6, #2
341838bc:	f001 8093 	beq.w	341849e6 <HAL_RCCEx_PeriphCLKConfig+0x1482>
341838c0:	2e01      	cmp	r6, #1
341838c2:	d127      	bne.n	34183914 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
341838c4:	2540      	movs	r5, #64	@ 0x40
341838c6:	4902      	ldr	r1, [pc, #8]	@ (341838d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341838c8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341838cc:	e022      	b.n	34183914 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
341838ce:	bf00      	nop
341838d0:	56028000 	.word	0x56028000
341838d4:	03020014 	.word	0x03020014
341838d8:	03030014 	.word	0x03030014
341838dc:	03010014 	.word	0x03010014
341838e0:	56028144 	.word	0x56028144
341838e4:	03020414 	.word	0x03020414
341838e8:	03030414 	.word	0x03030414
341838ec:	03010414 	.word	0x03010414
341838f0:	03020814 	.word	0x03020814
341838f4:	03030814 	.word	0x03030814
341838f8:	03010814 	.word	0x03010814
341838fc:	0302001c 	.word	0x0302001c
34183900:	0303001c 	.word	0x0303001c
34183904:	0301001c 	.word	0x0301001c
34183908:	0302041c 	.word	0x0302041c
3418390c:	0303041c 	.word	0x0303041c
34183910:	0301041c 	.word	0x0301041c
34183914:	f8d4 10e0 	ldr.w	r1, [r4, #224]	@ 0xe0
34183918:	4fb6      	ldr	r7, [pc, #728]	@ (34183bf4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418391a:	1e4d      	subs	r5, r1, #1
3418391c:	f8d7 1148 	ldr.w	r1, [r7, #328]	@ 0x148
34183920:	f021 01f3 	bic.w	r1, r1, #243	@ 0xf3
34183924:	4331      	orrs	r1, r6
34183926:	ea41 1105 	orr.w	r1, r1, r5, lsl #4
3418392a:	f8c7 1148 	str.w	r1, [r7, #328]	@ 0x148
3418392e:	0559      	lsls	r1, r3, #21
34183930:	d512      	bpl.n	34183958 <HAL_RCCEx_PeriphCLKConfig+0x3f4>
34183932:	f8d4 50e4 	ldr.w	r5, [r4, #228]	@ 0xe4
34183936:	2d02      	cmp	r5, #2
34183938:	f001 813f 	beq.w	34184bba <HAL_RCCEx_PeriphCLKConfig+0x1656>
3418393c:	2d01      	cmp	r5, #1
3418393e:	d103      	bne.n	34183948 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34183940:	2640      	movs	r6, #64	@ 0x40
34183942:	49ac      	ldr	r1, [pc, #688]	@ (34183bf4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183944:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183948:	4eaa      	ldr	r6, [pc, #680]	@ (34183bf4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418394a:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
3418394e:	f021 0103 	bic.w	r1, r1, #3
34183952:	4329      	orrs	r1, r5
34183954:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34183958:	04df      	lsls	r7, r3, #19
3418395a:	d51e      	bpl.n	3418399a <HAL_RCCEx_PeriphCLKConfig+0x436>
3418395c:	f8d4 10e8 	ldr.w	r1, [r4, #232]	@ 0xe8
34183960:	4da5      	ldr	r5, [pc, #660]	@ (34183bf8 <HAL_RCCEx_PeriphCLKConfig+0x694>)
34183962:	42a9      	cmp	r1, r5
34183964:	f001 806b 	beq.w	34184a3e <HAL_RCCEx_PeriphCLKConfig+0x14da>
34183968:	4da4      	ldr	r5, [pc, #656]	@ (34183bfc <HAL_RCCEx_PeriphCLKConfig+0x698>)
3418396a:	42a9      	cmp	r1, r5
3418396c:	f001 8487 	beq.w	3418527e <HAL_RCCEx_PeriphCLKConfig+0x1d1a>
34183970:	4da3      	ldr	r5, [pc, #652]	@ (34183c00 <HAL_RCCEx_PeriphCLKConfig+0x69c>)
34183972:	42a9      	cmp	r1, r5
34183974:	f000 860f 	beq.w	34184596 <HAL_RCCEx_PeriphCLKConfig+0x1032>
34183978:	4ea2      	ldr	r6, [pc, #648]	@ (34183c04 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418397a:	b2cf      	uxtb	r7, r1
3418397c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183980:	59bd      	ldr	r5, [r7, r6]
34183982:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183986:	fa0c fc0e 	lsl.w	ip, ip, lr
3418398a:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418398e:	ea25 050c 	bic.w	r5, r5, ip
34183992:	fa01 f10e 	lsl.w	r1, r1, lr
34183996:	4329      	orrs	r1, r5
34183998:	51b9      	str	r1, [r7, r6]
3418399a:	049e      	lsls	r6, r3, #18
3418399c:	d51e      	bpl.n	341839dc <HAL_RCCEx_PeriphCLKConfig+0x478>
3418399e:	f8d4 10ec 	ldr.w	r1, [r4, #236]	@ 0xec
341839a2:	4d99      	ldr	r5, [pc, #612]	@ (34183c08 <HAL_RCCEx_PeriphCLKConfig+0x6a4>)
341839a4:	42a9      	cmp	r1, r5
341839a6:	f001 8134 	beq.w	34184c12 <HAL_RCCEx_PeriphCLKConfig+0x16ae>
341839aa:	4d98      	ldr	r5, [pc, #608]	@ (34183c0c <HAL_RCCEx_PeriphCLKConfig+0x6a8>)
341839ac:	42a9      	cmp	r1, r5
341839ae:	f001 83a9 	beq.w	34185104 <HAL_RCCEx_PeriphCLKConfig+0x1ba0>
341839b2:	4d97      	ldr	r5, [pc, #604]	@ (34183c10 <HAL_RCCEx_PeriphCLKConfig+0x6ac>)
341839b4:	42a9      	cmp	r1, r5
341839b6:	f000 8600 	beq.w	341845ba <HAL_RCCEx_PeriphCLKConfig+0x1056>
341839ba:	4e92      	ldr	r6, [pc, #584]	@ (34183c04 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341839bc:	b2cf      	uxtb	r7, r1
341839be:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341839c2:	59bd      	ldr	r5, [r7, r6]
341839c4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341839c8:	fa0c fc0e 	lsl.w	ip, ip, lr
341839cc:	f3c1 4107 	ubfx	r1, r1, #16, #8
341839d0:	ea25 050c 	bic.w	r5, r5, ip
341839d4:	fa01 f10e 	lsl.w	r1, r1, lr
341839d8:	4329      	orrs	r1, r5
341839da:	51b9      	str	r1, [r7, r6]
341839dc:	045d      	lsls	r5, r3, #17
341839de:	d51e      	bpl.n	34183a1e <HAL_RCCEx_PeriphCLKConfig+0x4ba>
341839e0:	f8d4 10f0 	ldr.w	r1, [r4, #240]	@ 0xf0
341839e4:	4d8b      	ldr	r5, [pc, #556]	@ (34183c14 <HAL_RCCEx_PeriphCLKConfig+0x6b0>)
341839e6:	42a9      	cmp	r1, r5
341839e8:	f001 803e 	beq.w	34184a68 <HAL_RCCEx_PeriphCLKConfig+0x1504>
341839ec:	4d8a      	ldr	r5, [pc, #552]	@ (34183c18 <HAL_RCCEx_PeriphCLKConfig+0x6b4>)
341839ee:	42a9      	cmp	r1, r5
341839f0:	f001 845a 	beq.w	341852a8 <HAL_RCCEx_PeriphCLKConfig+0x1d44>
341839f4:	4d89      	ldr	r5, [pc, #548]	@ (34183c1c <HAL_RCCEx_PeriphCLKConfig+0x6b8>)
341839f6:	42a9      	cmp	r1, r5
341839f8:	f000 85d9 	beq.w	341845ae <HAL_RCCEx_PeriphCLKConfig+0x104a>
341839fc:	4e81      	ldr	r6, [pc, #516]	@ (34183c04 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341839fe:	b2cf      	uxtb	r7, r1
34183a00:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183a04:	59bd      	ldr	r5, [r7, r6]
34183a06:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183a0a:	fa0c fc0e 	lsl.w	ip, ip, lr
34183a0e:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183a12:	ea25 050c 	bic.w	r5, r5, ip
34183a16:	fa01 f10e 	lsl.w	r1, r1, lr
34183a1a:	4329      	orrs	r1, r5
34183a1c:	51b9      	str	r1, [r7, r6]
34183a1e:	0418      	lsls	r0, r3, #16
34183a20:	d51e      	bpl.n	34183a60 <HAL_RCCEx_PeriphCLKConfig+0x4fc>
34183a22:	f8d4 10f4 	ldr.w	r1, [r4, #244]	@ 0xf4
34183a26:	4d7e      	ldr	r5, [pc, #504]	@ (34183c20 <HAL_RCCEx_PeriphCLKConfig+0x6bc>)
34183a28:	42a9      	cmp	r1, r5
34183a2a:	f001 8072 	beq.w	34184b12 <HAL_RCCEx_PeriphCLKConfig+0x15ae>
34183a2e:	4d7d      	ldr	r5, [pc, #500]	@ (34183c24 <HAL_RCCEx_PeriphCLKConfig+0x6c0>)
34183a30:	42a9      	cmp	r1, r5
34183a32:	f001 82e6 	beq.w	34185002 <HAL_RCCEx_PeriphCLKConfig+0x1a9e>
34183a36:	4d7c      	ldr	r5, [pc, #496]	@ (34183c28 <HAL_RCCEx_PeriphCLKConfig+0x6c4>)
34183a38:	42a9      	cmp	r1, r5
34183a3a:	f000 85ee 	beq.w	3418461a <HAL_RCCEx_PeriphCLKConfig+0x10b6>
34183a3e:	4e71      	ldr	r6, [pc, #452]	@ (34183c04 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183a40:	b2cf      	uxtb	r7, r1
34183a42:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183a46:	59bd      	ldr	r5, [r7, r6]
34183a48:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183a4c:	fa0c fc0e 	lsl.w	ip, ip, lr
34183a50:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183a54:	ea25 050c 	bic.w	r5, r5, ip
34183a58:	fa01 f10e 	lsl.w	r1, r1, lr
34183a5c:	4329      	orrs	r1, r5
34183a5e:	51b9      	str	r1, [r7, r6]
34183a60:	03d9      	lsls	r1, r3, #15
34183a62:	d51e      	bpl.n	34183aa2 <HAL_RCCEx_PeriphCLKConfig+0x53e>
34183a64:	f8d4 10f8 	ldr.w	r1, [r4, #248]	@ 0xf8
34183a68:	4d70      	ldr	r5, [pc, #448]	@ (34183c2c <HAL_RCCEx_PeriphCLKConfig+0x6c8>)
34183a6a:	42a9      	cmp	r1, r5
34183a6c:	f000 8750 	beq.w	34184910 <HAL_RCCEx_PeriphCLKConfig+0x13ac>
34183a70:	4d6f      	ldr	r5, [pc, #444]	@ (34183c30 <HAL_RCCEx_PeriphCLKConfig+0x6cc>)
34183a72:	42a9      	cmp	r1, r5
34183a74:	f001 8481 	beq.w	3418537a <HAL_RCCEx_PeriphCLKConfig+0x1e16>
34183a78:	4d6e      	ldr	r5, [pc, #440]	@ (34183c34 <HAL_RCCEx_PeriphCLKConfig+0x6d0>)
34183a7a:	42a9      	cmp	r1, r5
34183a7c:	f000 8591 	beq.w	341845a2 <HAL_RCCEx_PeriphCLKConfig+0x103e>
34183a80:	4e60      	ldr	r6, [pc, #384]	@ (34183c04 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183a82:	b2cf      	uxtb	r7, r1
34183a84:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183a88:	59bd      	ldr	r5, [r7, r6]
34183a8a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183a8e:	fa0c fc0e 	lsl.w	ip, ip, lr
34183a92:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183a96:	ea25 050c 	bic.w	r5, r5, ip
34183a9a:	fa01 f10e 	lsl.w	r1, r1, lr
34183a9e:	4329      	orrs	r1, r5
34183aa0:	51b9      	str	r1, [r7, r6]
34183aa2:	039f      	lsls	r7, r3, #14
34183aa4:	d51e      	bpl.n	34183ae4 <HAL_RCCEx_PeriphCLKConfig+0x580>
34183aa6:	f8d4 10fc 	ldr.w	r1, [r4, #252]	@ 0xfc
34183aaa:	4d63      	ldr	r5, [pc, #396]	@ (34183c38 <HAL_RCCEx_PeriphCLKConfig+0x6d4>)
34183aac:	42a9      	cmp	r1, r5
34183aae:	f000 86dc 	beq.w	3418486a <HAL_RCCEx_PeriphCLKConfig+0x1306>
34183ab2:	4d62      	ldr	r5, [pc, #392]	@ (34183c3c <HAL_RCCEx_PeriphCLKConfig+0x6d8>)
34183ab4:	42a9      	cmp	r1, r5
34183ab6:	f001 84df 	beq.w	34185478 <HAL_RCCEx_PeriphCLKConfig+0x1f14>
34183aba:	4d61      	ldr	r5, [pc, #388]	@ (34183c40 <HAL_RCCEx_PeriphCLKConfig+0x6dc>)
34183abc:	42a9      	cmp	r1, r5
34183abe:	f000 8594 	beq.w	341845ea <HAL_RCCEx_PeriphCLKConfig+0x1086>
34183ac2:	4e50      	ldr	r6, [pc, #320]	@ (34183c04 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183ac4:	b2cf      	uxtb	r7, r1
34183ac6:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183aca:	59bd      	ldr	r5, [r7, r6]
34183acc:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183ad0:	fa0c fc0e 	lsl.w	ip, ip, lr
34183ad4:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183ad8:	ea25 050c 	bic.w	r5, r5, ip
34183adc:	fa01 f10e 	lsl.w	r1, r1, lr
34183ae0:	4329      	orrs	r1, r5
34183ae2:	51b9      	str	r1, [r7, r6]
34183ae4:	035e      	lsls	r6, r3, #13
34183ae6:	d51d      	bpl.n	34183b24 <HAL_RCCEx_PeriphCLKConfig+0x5c0>
34183ae8:	f8d4 1100 	ldr.w	r1, [r4, #256]	@ 0x100
34183aec:	4d55      	ldr	r5, [pc, #340]	@ (34183c44 <HAL_RCCEx_PeriphCLKConfig+0x6e0>)
34183aee:	42a9      	cmp	r1, r5
34183af0:	f000 8790 	beq.w	34184a14 <HAL_RCCEx_PeriphCLKConfig+0x14b0>
34183af4:	4d54      	ldr	r5, [pc, #336]	@ (34183c48 <HAL_RCCEx_PeriphCLKConfig+0x6e4>)
34183af6:	42a9      	cmp	r1, r5
34183af8:	d103      	bne.n	34183b02 <HAL_RCCEx_PeriphCLKConfig+0x59e>
34183afa:	2640      	movs	r6, #64	@ 0x40
34183afc:	4d3d      	ldr	r5, [pc, #244]	@ (34183bf4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183afe:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183b02:	4e40      	ldr	r6, [pc, #256]	@ (34183c04 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183b04:	b2cf      	uxtb	r7, r1
34183b06:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183b0a:	59bd      	ldr	r5, [r7, r6]
34183b0c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183b10:	fa0c fc0e 	lsl.w	ip, ip, lr
34183b14:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183b18:	ea25 050c 	bic.w	r5, r5, ip
34183b1c:	fa01 f10e 	lsl.w	r1, r1, lr
34183b20:	4329      	orrs	r1, r5
34183b22:	51b9      	str	r1, [r7, r6]
34183b24:	031d      	lsls	r5, r3, #12
34183b26:	d51d      	bpl.n	34183b64 <HAL_RCCEx_PeriphCLKConfig+0x600>
34183b28:	f8d4 1104 	ldr.w	r1, [r4, #260]	@ 0x104
34183b2c:	4d47      	ldr	r5, [pc, #284]	@ (34183c4c <HAL_RCCEx_PeriphCLKConfig+0x6e8>)
34183b2e:	42a9      	cmp	r1, r5
34183b30:	f001 8019 	beq.w	34184b66 <HAL_RCCEx_PeriphCLKConfig+0x1602>
34183b34:	4d46      	ldr	r5, [pc, #280]	@ (34183c50 <HAL_RCCEx_PeriphCLKConfig+0x6ec>)
34183b36:	42a9      	cmp	r1, r5
34183b38:	d103      	bne.n	34183b42 <HAL_RCCEx_PeriphCLKConfig+0x5de>
34183b3a:	2640      	movs	r6, #64	@ 0x40
34183b3c:	4d2d      	ldr	r5, [pc, #180]	@ (34183bf4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183b3e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183b42:	4e30      	ldr	r6, [pc, #192]	@ (34183c04 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183b44:	b2cf      	uxtb	r7, r1
34183b46:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183b4a:	59bd      	ldr	r5, [r7, r6]
34183b4c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183b50:	fa0c fc0e 	lsl.w	ip, ip, lr
34183b54:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183b58:	ea25 050c 	bic.w	r5, r5, ip
34183b5c:	fa01 f10e 	lsl.w	r1, r1, lr
34183b60:	4329      	orrs	r1, r5
34183b62:	51b9      	str	r1, [r7, r6]
34183b64:	02d8      	lsls	r0, r3, #11
34183b66:	d51d      	bpl.n	34183ba4 <HAL_RCCEx_PeriphCLKConfig+0x640>
34183b68:	f8d4 1108 	ldr.w	r1, [r4, #264]	@ 0x108
34183b6c:	4d39      	ldr	r5, [pc, #228]	@ (34183c54 <HAL_RCCEx_PeriphCLKConfig+0x6f0>)
34183b6e:	42a9      	cmp	r1, r5
34183b70:	f000 878f 	beq.w	34184a92 <HAL_RCCEx_PeriphCLKConfig+0x152e>
34183b74:	4d38      	ldr	r5, [pc, #224]	@ (34183c58 <HAL_RCCEx_PeriphCLKConfig+0x6f4>)
34183b76:	42a9      	cmp	r1, r5
34183b78:	d103      	bne.n	34183b82 <HAL_RCCEx_PeriphCLKConfig+0x61e>
34183b7a:	2640      	movs	r6, #64	@ 0x40
34183b7c:	4d1d      	ldr	r5, [pc, #116]	@ (34183bf4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183b7e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183b82:	4e20      	ldr	r6, [pc, #128]	@ (34183c04 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183b84:	b2cf      	uxtb	r7, r1
34183b86:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183b8a:	59bd      	ldr	r5, [r7, r6]
34183b8c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183b90:	fa0c fc0e 	lsl.w	ip, ip, lr
34183b94:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183b98:	ea25 050c 	bic.w	r5, r5, ip
34183b9c:	fa01 f10e 	lsl.w	r1, r1, lr
34183ba0:	4329      	orrs	r1, r5
34183ba2:	51b9      	str	r1, [r7, r6]
34183ba4:	0299      	lsls	r1, r3, #10
34183ba6:	d51d      	bpl.n	34183be4 <HAL_RCCEx_PeriphCLKConfig+0x680>
34183ba8:	f8d4 110c 	ldr.w	r1, [r4, #268]	@ 0x10c
34183bac:	4d2b      	ldr	r5, [pc, #172]	@ (34183c5c <HAL_RCCEx_PeriphCLKConfig+0x6f8>)
34183bae:	42a9      	cmp	r1, r5
34183bb0:	f000 85f4 	beq.w	3418479c <HAL_RCCEx_PeriphCLKConfig+0x1238>
34183bb4:	4d2a      	ldr	r5, [pc, #168]	@ (34183c60 <HAL_RCCEx_PeriphCLKConfig+0x6fc>)
34183bb6:	42a9      	cmp	r1, r5
34183bb8:	d103      	bne.n	34183bc2 <HAL_RCCEx_PeriphCLKConfig+0x65e>
34183bba:	2640      	movs	r6, #64	@ 0x40
34183bbc:	4d0d      	ldr	r5, [pc, #52]	@ (34183bf4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183bbe:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183bc2:	4e10      	ldr	r6, [pc, #64]	@ (34183c04 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183bc4:	b2cf      	uxtb	r7, r1
34183bc6:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183bca:	59bd      	ldr	r5, [r7, r6]
34183bcc:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183bd0:	fa0c fc0e 	lsl.w	ip, ip, lr
34183bd4:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183bd8:	ea25 050c 	bic.w	r5, r5, ip
34183bdc:	fa01 f10e 	lsl.w	r1, r1, lr
34183be0:	4329      	orrs	r1, r5
34183be2:	51b9      	str	r1, [r7, r6]
34183be4:	025f      	lsls	r7, r3, #9
34183be6:	d559      	bpl.n	34183c9c <HAL_RCCEx_PeriphCLKConfig+0x738>
34183be8:	f8d4 1110 	ldr.w	r1, [r4, #272]	@ 0x110
34183bec:	4d1d      	ldr	r5, [pc, #116]	@ (34183c64 <HAL_RCCEx_PeriphCLKConfig+0x700>)
34183bee:	42a9      	cmp	r1, r5
34183bf0:	e03a      	b.n	34183c68 <HAL_RCCEx_PeriphCLKConfig+0x704>
34183bf2:	bf00      	nop
34183bf4:	56028000 	.word	0x56028000
34183bf8:	0702000c 	.word	0x0702000c
34183bfc:	0703000c 	.word	0x0703000c
34183c00:	0701000c 	.word	0x0701000c
34183c04:	56028144 	.word	0x56028144
34183c08:	0702040c 	.word	0x0702040c
34183c0c:	0703040c 	.word	0x0703040c
34183c10:	0701040c 	.word	0x0701040c
34183c14:	0702080c 	.word	0x0702080c
34183c18:	0703080c 	.word	0x0703080c
34183c1c:	0701080c 	.word	0x0701080c
34183c20:	07020c0c 	.word	0x07020c0c
34183c24:	07030c0c 	.word	0x07030c0c
34183c28:	07010c0c 	.word	0x07010c0c
34183c2c:	0702100c 	.word	0x0702100c
34183c30:	0703100c 	.word	0x0703100c
34183c34:	0701100c 	.word	0x0701100c
34183c38:	0702140c 	.word	0x0702140c
34183c3c:	0703140c 	.word	0x0703140c
34183c40:	0701140c 	.word	0x0701140c
34183c44:	0702082c 	.word	0x0702082c
34183c48:	0701082c 	.word	0x0701082c
34183c4c:	07020c2c 	.word	0x07020c2c
34183c50:	07010c2c 	.word	0x07010c2c
34183c54:	0702102c 	.word	0x0702102c
34183c58:	0701102c 	.word	0x0701102c
34183c5c:	0702142c 	.word	0x0702142c
34183c60:	0701142c 	.word	0x0701142c
34183c64:	0702182c 	.word	0x0702182c
34183c68:	f001 807b 	beq.w	34184d62 <HAL_RCCEx_PeriphCLKConfig+0x17fe>
34183c6c:	4dbf      	ldr	r5, [pc, #764]	@ (34183f6c <HAL_RCCEx_PeriphCLKConfig+0xa08>)
34183c6e:	42a9      	cmp	r1, r5
34183c70:	d103      	bne.n	34183c7a <HAL_RCCEx_PeriphCLKConfig+0x716>
34183c72:	2640      	movs	r6, #64	@ 0x40
34183c74:	4dbe      	ldr	r5, [pc, #760]	@ (34183f70 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183c76:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c7a:	4ebe      	ldr	r6, [pc, #760]	@ (34183f74 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183c7c:	b2cf      	uxtb	r7, r1
34183c7e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183c82:	59bd      	ldr	r5, [r7, r6]
34183c84:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183c88:	fa0c fc0e 	lsl.w	ip, ip, lr
34183c8c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183c90:	ea25 050c 	bic.w	r5, r5, ip
34183c94:	fa01 f10e 	lsl.w	r1, r1, lr
34183c98:	4329      	orrs	r1, r5
34183c9a:	51b9      	str	r1, [r7, r6]
34183c9c:	021e      	lsls	r6, r3, #8
34183c9e:	d515      	bpl.n	34183ccc <HAL_RCCEx_PeriphCLKConfig+0x768>
34183ca0:	f8d4 5114 	ldr.w	r5, [r4, #276]	@ 0x114
34183ca4:	f5b5 7f00 	cmp.w	r5, #512	@ 0x200
34183ca8:	f001 80c7 	beq.w	34184e3a <HAL_RCCEx_PeriphCLKConfig+0x18d6>
34183cac:	f5b5 7f40 	cmp.w	r5, #768	@ 0x300
34183cb0:	f001 8291 	beq.w	341851d6 <HAL_RCCEx_PeriphCLKConfig+0x1c72>
34183cb4:	f5b5 7f80 	cmp.w	r5, #256	@ 0x100
34183cb8:	f000 84e8 	beq.w	3418468c <HAL_RCCEx_PeriphCLKConfig+0x1128>
34183cbc:	4eac      	ldr	r6, [pc, #688]	@ (34183f70 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183cbe:	f8d6 1178 	ldr.w	r1, [r6, #376]	@ 0x178
34183cc2:	f421 61e0 	bic.w	r1, r1, #1792	@ 0x700
34183cc6:	4329      	orrs	r1, r5
34183cc8:	f8c6 1178 	str.w	r1, [r6, #376]	@ 0x178
34183ccc:	01dd      	lsls	r5, r3, #7
34183cce:	d514      	bpl.n	34183cfa <HAL_RCCEx_PeriphCLKConfig+0x796>
34183cd0:	f8d4 5118 	ldr.w	r5, [r4, #280]	@ 0x118
34183cd4:	f1b5 7f00 	cmp.w	r5, #33554432	@ 0x2000000
34183cd8:	f000 86f0 	beq.w	34184abc <HAL_RCCEx_PeriphCLKConfig+0x1558>
34183cdc:	f1b5 7f80 	cmp.w	r5, #16777216	@ 0x1000000
34183ce0:	d103      	bne.n	34183cea <HAL_RCCEx_PeriphCLKConfig+0x786>
34183ce2:	2640      	movs	r6, #64	@ 0x40
34183ce4:	49a2      	ldr	r1, [pc, #648]	@ (34183f70 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183ce6:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183cea:	4ea1      	ldr	r6, [pc, #644]	@ (34183f70 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183cec:	f8d6 1150 	ldr.w	r1, [r6, #336]	@ 0x150
34183cf0:	f021 7140 	bic.w	r1, r1, #50331648	@ 0x3000000
34183cf4:	4329      	orrs	r1, r5
34183cf6:	f8c6 1150 	str.w	r1, [r6, #336]	@ 0x150
34183cfa:	0198      	lsls	r0, r3, #6
34183cfc:	d515      	bpl.n	34183d2a <HAL_RCCEx_PeriphCLKConfig+0x7c6>
34183cfe:	f8d4 511c 	ldr.w	r5, [r4, #284]	@ 0x11c
34183d02:	f5b5 3f00 	cmp.w	r5, #131072	@ 0x20000
34183d06:	f001 8017 	beq.w	34184d38 <HAL_RCCEx_PeriphCLKConfig+0x17d4>
34183d0a:	f5b5 3f40 	cmp.w	r5, #196608	@ 0x30000
34183d0e:	f001 8349 	beq.w	341853a4 <HAL_RCCEx_PeriphCLKConfig+0x1e40>
34183d12:	f5b5 3f80 	cmp.w	r5, #65536	@ 0x10000
34183d16:	f000 84ae 	beq.w	34184676 <HAL_RCCEx_PeriphCLKConfig+0x1112>
34183d1a:	4e95      	ldr	r6, [pc, #596]	@ (34183f70 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183d1c:	f8d6 1154 	ldr.w	r1, [r6, #340]	@ 0x154
34183d20:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
34183d24:	4329      	orrs	r1, r5
34183d26:	f8c6 1154 	str.w	r1, [r6, #340]	@ 0x154
34183d2a:	0159      	lsls	r1, r3, #5
34183d2c:	d512      	bpl.n	34183d54 <HAL_RCCEx_PeriphCLKConfig+0x7f0>
34183d2e:	f8d4 5120 	ldr.w	r5, [r4, #288]	@ 0x120
34183d32:	2d20      	cmp	r5, #32
34183d34:	f001 802c 	beq.w	34184d90 <HAL_RCCEx_PeriphCLKConfig+0x182c>
34183d38:	2d10      	cmp	r5, #16
34183d3a:	d103      	bne.n	34183d44 <HAL_RCCEx_PeriphCLKConfig+0x7e0>
34183d3c:	2640      	movs	r6, #64	@ 0x40
34183d3e:	498c      	ldr	r1, [pc, #560]	@ (34183f70 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183d40:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183d44:	4e8a      	ldr	r6, [pc, #552]	@ (34183f70 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183d46:	f8d6 115c 	ldr.w	r1, [r6, #348]	@ 0x15c
34183d4a:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
34183d4e:	4329      	orrs	r1, r5
34183d50:	f8c6 115c 	str.w	r1, [r6, #348]	@ 0x15c
34183d54:	00df      	lsls	r7, r3, #3
34183d56:	d521      	bpl.n	34183d9c <HAL_RCCEx_PeriphCLKConfig+0x838>
34183d58:	f8d4 1124 	ldr.w	r1, [r4, #292]	@ 0x124
34183d5c:	4d86      	ldr	r5, [pc, #536]	@ (34183f78 <HAL_RCCEx_PeriphCLKConfig+0xa14>)
34183d5e:	42a9      	cmp	r1, r5
34183d60:	f001 80d2 	beq.w	34184f08 <HAL_RCCEx_PeriphCLKConfig+0x19a4>
34183d64:	4d85      	ldr	r5, [pc, #532]	@ (34183f7c <HAL_RCCEx_PeriphCLKConfig+0xa18>)
34183d66:	42a9      	cmp	r1, r5
34183d68:	f001 81e1 	beq.w	3418512e <HAL_RCCEx_PeriphCLKConfig+0x1bca>
34183d6c:	4d84      	ldr	r5, [pc, #528]	@ (34183f80 <HAL_RCCEx_PeriphCLKConfig+0xa1c>)
34183d6e:	42a9      	cmp	r1, r5
34183d70:	f000 8498 	beq.w	341846a4 <HAL_RCCEx_PeriphCLKConfig+0x1140>
34183d74:	4e7f      	ldr	r6, [pc, #508]	@ (34183f74 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183d76:	fa5f fe81 	uxtb.w	lr, r1
34183d7a:	f3c1 2704 	ubfx	r7, r1, #8, #5
34183d7e:	f85e 5006 	ldr.w	r5, [lr, r6]
34183d82:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183d86:	fa0c fc07 	lsl.w	ip, ip, r7
34183d8a:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183d8e:	ea25 0c0c 	bic.w	ip, r5, ip
34183d92:	40b9      	lsls	r1, r7
34183d94:	ea4c 0101 	orr.w	r1, ip, r1
34183d98:	f84e 1006 	str.w	r1, [lr, r6]
34183d9c:	009e      	lsls	r6, r3, #2
34183d9e:	d520      	bpl.n	34183de2 <HAL_RCCEx_PeriphCLKConfig+0x87e>
34183da0:	f8d4 3128 	ldr.w	r3, [r4, #296]	@ 0x128
34183da4:	4977      	ldr	r1, [pc, #476]	@ (34183f84 <HAL_RCCEx_PeriphCLKConfig+0xa20>)
34183da6:	428b      	cmp	r3, r1
34183da8:	f000 869f 	beq.w	34184aea <HAL_RCCEx_PeriphCLKConfig+0x1586>
34183dac:	4976      	ldr	r1, [pc, #472]	@ (34183f88 <HAL_RCCEx_PeriphCLKConfig+0xa24>)
34183dae:	428b      	cmp	r3, r1
34183db0:	f001 8113 	beq.w	34184fda <HAL_RCCEx_PeriphCLKConfig+0x1a76>
34183db4:	4975      	ldr	r1, [pc, #468]	@ (34183f8c <HAL_RCCEx_PeriphCLKConfig+0xa28>)
34183db6:	428b      	cmp	r3, r1
34183db8:	f000 8441 	beq.w	3418463e <HAL_RCCEx_PeriphCLKConfig+0x10da>
34183dbc:	4e6d      	ldr	r6, [pc, #436]	@ (34183f74 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183dbe:	fa5f fc83 	uxtb.w	ip, r3
34183dc2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183dc6:	f85c 1006 	ldr.w	r1, [ip, r6]
34183dca:	0e1d      	lsrs	r5, r3, #24
34183dcc:	fa05 f50e 	lsl.w	r5, r5, lr
34183dd0:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183dd4:	ea21 0105 	bic.w	r1, r1, r5
34183dd8:	fa03 f30e 	lsl.w	r3, r3, lr
34183ddc:	430b      	orrs	r3, r1
34183dde:	f84c 3006 	str.w	r3, [ip, r6]
34183de2:	07d5      	lsls	r5, r2, #31
34183de4:	d512      	bpl.n	34183e0c <HAL_RCCEx_PeriphCLKConfig+0x8a8>
34183de6:	f8d4 114c 	ldr.w	r1, [r4, #332]	@ 0x14c
34183dea:	2902      	cmp	r1, #2
34183dec:	f000 84eb 	beq.w	341847c6 <HAL_RCCEx_PeriphCLKConfig+0x1262>
34183df0:	2903      	cmp	r1, #3
34183df2:	f001 82ec 	beq.w	341853ce <HAL_RCCEx_PeriphCLKConfig+0x1e6a>
34183df6:	2901      	cmp	r1, #1
34183df8:	f000 8437 	beq.w	3418466a <HAL_RCCEx_PeriphCLKConfig+0x1106>
34183dfc:	4d5c      	ldr	r5, [pc, #368]	@ (34183f70 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183dfe:	f8d5 3164 	ldr.w	r3, [r5, #356]	@ 0x164
34183e02:	f023 0307 	bic.w	r3, r3, #7
34183e06:	430b      	orrs	r3, r1
34183e08:	f8c5 3164 	str.w	r3, [r5, #356]	@ 0x164
34183e0c:	0790      	lsls	r0, r2, #30
34183e0e:	d520      	bpl.n	34183e52 <HAL_RCCEx_PeriphCLKConfig+0x8ee>
34183e10:	f8d4 3134 	ldr.w	r3, [r4, #308]	@ 0x134
34183e14:	495e      	ldr	r1, [pc, #376]	@ (34183f90 <HAL_RCCEx_PeriphCLKConfig+0xa2c>)
34183e16:	428b      	cmp	r3, r1
34183e18:	f000 87d1 	beq.w	34184dbe <HAL_RCCEx_PeriphCLKConfig+0x185a>
34183e1c:	495d      	ldr	r1, [pc, #372]	@ (34183f94 <HAL_RCCEx_PeriphCLKConfig+0xa30>)
34183e1e:	428b      	cmp	r3, r1
34183e20:	f001 81ee 	beq.w	34185200 <HAL_RCCEx_PeriphCLKConfig+0x1c9c>
34183e24:	495c      	ldr	r1, [pc, #368]	@ (34183f98 <HAL_RCCEx_PeriphCLKConfig+0xa34>)
34183e26:	428b      	cmp	r3, r1
34183e28:	f000 8414 	beq.w	34184654 <HAL_RCCEx_PeriphCLKConfig+0x10f0>
34183e2c:	4e51      	ldr	r6, [pc, #324]	@ (34183f74 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183e2e:	fa5f fc83 	uxtb.w	ip, r3
34183e32:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183e36:	f85c 1006 	ldr.w	r1, [ip, r6]
34183e3a:	0e1d      	lsrs	r5, r3, #24
34183e3c:	fa05 f50e 	lsl.w	r5, r5, lr
34183e40:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183e44:	ea21 0105 	bic.w	r1, r1, r5
34183e48:	fa03 f30e 	lsl.w	r3, r3, lr
34183e4c:	430b      	orrs	r3, r1
34183e4e:	f84c 3006 	str.w	r3, [ip, r6]
34183e52:	0751      	lsls	r1, r2, #29
34183e54:	d520      	bpl.n	34183e98 <HAL_RCCEx_PeriphCLKConfig+0x934>
34183e56:	f8d4 3138 	ldr.w	r3, [r4, #312]	@ 0x138
34183e5a:	4950      	ldr	r1, [pc, #320]	@ (34183f9c <HAL_RCCEx_PeriphCLKConfig+0xa38>)
34183e5c:	428b      	cmp	r3, r1
34183e5e:	f001 8001 	beq.w	34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1900>
34183e62:	494f      	ldr	r1, [pc, #316]	@ (34183fa0 <HAL_RCCEx_PeriphCLKConfig+0xa3c>)
34183e64:	428b      	cmp	r3, r1
34183e66:	f001 8177 	beq.w	34185158 <HAL_RCCEx_PeriphCLKConfig+0x1bf4>
34183e6a:	494e      	ldr	r1, [pc, #312]	@ (34183fa4 <HAL_RCCEx_PeriphCLKConfig+0xa40>)
34183e6c:	428b      	cmp	r3, r1
34183e6e:	f000 8413 	beq.w	34184698 <HAL_RCCEx_PeriphCLKConfig+0x1134>
34183e72:	4e40      	ldr	r6, [pc, #256]	@ (34183f74 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183e74:	fa5f fc83 	uxtb.w	ip, r3
34183e78:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183e7c:	f85c 1006 	ldr.w	r1, [ip, r6]
34183e80:	0e1d      	lsrs	r5, r3, #24
34183e82:	fa05 f50e 	lsl.w	r5, r5, lr
34183e86:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183e8a:	ea21 0105 	bic.w	r1, r1, r5
34183e8e:	fa03 f30e 	lsl.w	r3, r3, lr
34183e92:	430b      	orrs	r3, r1
34183e94:	f84c 3006 	str.w	r3, [ip, r6]
34183e98:	0713      	lsls	r3, r2, #28
34183e9a:	d520      	bpl.n	34183ede <HAL_RCCEx_PeriphCLKConfig+0x97a>
34183e9c:	f8d4 313c 	ldr.w	r3, [r4, #316]	@ 0x13c
34183ea0:	4941      	ldr	r1, [pc, #260]	@ (34183fa8 <HAL_RCCEx_PeriphCLKConfig+0xa44>)
34183ea2:	428b      	cmp	r3, r1
34183ea4:	f000 84a3 	beq.w	341847ee <HAL_RCCEx_PeriphCLKConfig+0x128a>
34183ea8:	4940      	ldr	r1, [pc, #256]	@ (34183fac <HAL_RCCEx_PeriphCLKConfig+0xa48>)
34183eaa:	428b      	cmp	r3, r1
34183eac:	f001 82f9 	beq.w	341854a2 <HAL_RCCEx_PeriphCLKConfig+0x1f3e>
34183eb0:	493f      	ldr	r1, [pc, #252]	@ (34183fb0 <HAL_RCCEx_PeriphCLKConfig+0xa4c>)
34183eb2:	428b      	cmp	r3, r1
34183eb4:	f000 83c9 	beq.w	3418464a <HAL_RCCEx_PeriphCLKConfig+0x10e6>
34183eb8:	4e2e      	ldr	r6, [pc, #184]	@ (34183f74 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183eba:	fa5f fc83 	uxtb.w	ip, r3
34183ebe:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183ec2:	f85c 1006 	ldr.w	r1, [ip, r6]
34183ec6:	0e1d      	lsrs	r5, r3, #24
34183ec8:	fa05 f50e 	lsl.w	r5, r5, lr
34183ecc:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183ed0:	ea21 0105 	bic.w	r1, r1, r5
34183ed4:	fa03 f30e 	lsl.w	r3, r3, lr
34183ed8:	430b      	orrs	r3, r1
34183eda:	f84c 3006 	str.w	r3, [ip, r6]
34183ede:	06d7      	lsls	r7, r2, #27
34183ee0:	d520      	bpl.n	34183f24 <HAL_RCCEx_PeriphCLKConfig+0x9c0>
34183ee2:	f8d4 3140 	ldr.w	r3, [r4, #320]	@ 0x140
34183ee6:	4933      	ldr	r1, [pc, #204]	@ (34183fb4 <HAL_RCCEx_PeriphCLKConfig+0xa50>)
34183ee8:	428b      	cmp	r3, r1
34183eea:	f000 8710 	beq.w	34184d0e <HAL_RCCEx_PeriphCLKConfig+0x17aa>
34183eee:	4932      	ldr	r1, [pc, #200]	@ (34183fb8 <HAL_RCCEx_PeriphCLKConfig+0xa54>)
34183ef0:	428b      	cmp	r3, r1
34183ef2:	f001 81af 	beq.w	34185254 <HAL_RCCEx_PeriphCLKConfig+0x1cf0>
34183ef6:	4931      	ldr	r1, [pc, #196]	@ (34183fbc <HAL_RCCEx_PeriphCLKConfig+0xa58>)
34183ef8:	428b      	cmp	r3, r1
34183efa:	f000 83c2 	beq.w	34184682 <HAL_RCCEx_PeriphCLKConfig+0x111e>
34183efe:	4e1d      	ldr	r6, [pc, #116]	@ (34183f74 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183f00:	fa5f fc83 	uxtb.w	ip, r3
34183f04:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183f08:	f85c 1006 	ldr.w	r1, [ip, r6]
34183f0c:	0e1d      	lsrs	r5, r3, #24
34183f0e:	fa05 f50e 	lsl.w	r5, r5, lr
34183f12:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183f16:	ea21 0105 	bic.w	r1, r1, r5
34183f1a:	fa03 f30e 	lsl.w	r3, r3, lr
34183f1e:	430b      	orrs	r3, r1
34183f20:	f84c 3006 	str.w	r3, [ip, r6]
34183f24:	0696      	lsls	r6, r2, #26
34183f26:	d551      	bpl.n	34183fcc <HAL_RCCEx_PeriphCLKConfig+0xa68>
34183f28:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34183f2c:	4924      	ldr	r1, [pc, #144]	@ (34183fc0 <HAL_RCCEx_PeriphCLKConfig+0xa5c>)
34183f2e:	428b      	cmp	r3, r1
34183f30:	f000 8471 	beq.w	34184816 <HAL_RCCEx_PeriphCLKConfig+0x12b2>
34183f34:	4923      	ldr	r1, [pc, #140]	@ (34183fc4 <HAL_RCCEx_PeriphCLKConfig+0xa60>)
34183f36:	428b      	cmp	r3, r1
34183f38:	f001 82c8 	beq.w	341854cc <HAL_RCCEx_PeriphCLKConfig+0x1f68>
34183f3c:	4922      	ldr	r1, [pc, #136]	@ (34183fc8 <HAL_RCCEx_PeriphCLKConfig+0xa64>)
34183f3e:	428b      	cmp	r3, r1
34183f40:	f000 838e 	beq.w	34184660 <HAL_RCCEx_PeriphCLKConfig+0x10fc>
34183f44:	4e0b      	ldr	r6, [pc, #44]	@ (34183f74 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183f46:	fa5f fc83 	uxtb.w	ip, r3
34183f4a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183f4e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183f52:	0e1d      	lsrs	r5, r3, #24
34183f54:	fa05 f50e 	lsl.w	r5, r5, lr
34183f58:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183f5c:	ea21 0105 	bic.w	r1, r1, r5
34183f60:	fa03 f30e 	lsl.w	r3, r3, lr
34183f64:	430b      	orrs	r3, r1
34183f66:	f84c 3006 	str.w	r3, [ip, r6]
34183f6a:	e02f      	b.n	34183fcc <HAL_RCCEx_PeriphCLKConfig+0xa68>
34183f6c:	0701182c 	.word	0x0701182c
34183f70:	56028000 	.word	0x56028000
34183f74:	56028144 	.word	0x56028144
34183f78:	07021418 	.word	0x07021418
34183f7c:	07031418 	.word	0x07031418
34183f80:	07011418 	.word	0x07011418
34183f84:	07021818 	.word	0x07021818
34183f88:	07031818 	.word	0x07031818
34183f8c:	07011818 	.word	0x07011818
34183f90:	07020420 	.word	0x07020420
34183f94:	07030420 	.word	0x07030420
34183f98:	07010420 	.word	0x07010420
34183f9c:	07020820 	.word	0x07020820
34183fa0:	07030820 	.word	0x07030820
34183fa4:	07010820 	.word	0x07010820
34183fa8:	07020c20 	.word	0x07020c20
34183fac:	07030c20 	.word	0x07030c20
34183fb0:	07010c20 	.word	0x07010c20
34183fb4:	07021020 	.word	0x07021020
34183fb8:	07031020 	.word	0x07031020
34183fbc:	07011020 	.word	0x07011020
34183fc0:	07021420 	.word	0x07021420
34183fc4:	07031420 	.word	0x07031420
34183fc8:	07011420 	.word	0x07011420
34183fcc:	0655      	lsls	r5, r2, #25
34183fce:	d520      	bpl.n	34184012 <HAL_RCCEx_PeriphCLKConfig+0xaae>
34183fd0:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
34183fd4:	49c4      	ldr	r1, [pc, #784]	@ (341842e8 <HAL_RCCEx_PeriphCLKConfig+0xd84>)
34183fd6:	428b      	cmp	r3, r1
34183fd8:	f000 8782 	beq.w	34184ee0 <HAL_RCCEx_PeriphCLKConfig+0x197c>
34183fdc:	49c3      	ldr	r1, [pc, #780]	@ (341842ec <HAL_RCCEx_PeriphCLKConfig+0xd88>)
34183fde:	428b      	cmp	r3, r1
34183fe0:	f000 87a7 	beq.w	34184f32 <HAL_RCCEx_PeriphCLKConfig+0x19ce>
34183fe4:	49c2      	ldr	r1, [pc, #776]	@ (341842f0 <HAL_RCCEx_PeriphCLKConfig+0xd8c>)
34183fe6:	428b      	cmp	r3, r1
34183fe8:	f000 8362 	beq.w	341846b0 <HAL_RCCEx_PeriphCLKConfig+0x114c>
34183fec:	4ec1      	ldr	r6, [pc, #772]	@ (341842f4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183fee:	fa5f fc83 	uxtb.w	ip, r3
34183ff2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183ff6:	f85c 1006 	ldr.w	r1, [ip, r6]
34183ffa:	0e1d      	lsrs	r5, r3, #24
34183ffc:	fa05 f50e 	lsl.w	r5, r5, lr
34184000:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184004:	ea21 0105 	bic.w	r1, r1, r5
34184008:	fa03 f30e 	lsl.w	r3, r3, lr
3418400c:	430b      	orrs	r3, r1
3418400e:	f84c 3006 	str.w	r3, [ip, r6]
34184012:	05d0      	lsls	r0, r2, #23
34184014:	d520      	bpl.n	34184058 <HAL_RCCEx_PeriphCLKConfig+0xaf4>
34184016:	f8d4 3150 	ldr.w	r3, [r4, #336]	@ 0x150
3418401a:	49b7      	ldr	r1, [pc, #732]	@ (341842f8 <HAL_RCCEx_PeriphCLKConfig+0xd94>)
3418401c:	428b      	cmp	r3, r1
3418401e:	f000 8735 	beq.w	34184e8c <HAL_RCCEx_PeriphCLKConfig+0x1928>
34184022:	49b6      	ldr	r1, [pc, #728]	@ (341842fc <HAL_RCCEx_PeriphCLKConfig+0xd98>)
34184024:	428b      	cmp	r3, r1
34184026:	f000 8799 	beq.w	34184f5c <HAL_RCCEx_PeriphCLKConfig+0x19f8>
3418402a:	49b5      	ldr	r1, [pc, #724]	@ (34184300 <HAL_RCCEx_PeriphCLKConfig+0xd9c>)
3418402c:	428b      	cmp	r3, r1
3418402e:	f000 834f 	beq.w	341846d0 <HAL_RCCEx_PeriphCLKConfig+0x116c>
34184032:	4eb0      	ldr	r6, [pc, #704]	@ (341842f4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184034:	fa5f fc83 	uxtb.w	ip, r3
34184038:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418403c:	f85c 1006 	ldr.w	r1, [ip, r6]
34184040:	0e1d      	lsrs	r5, r3, #24
34184042:	fa05 f50e 	lsl.w	r5, r5, lr
34184046:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418404a:	ea21 0105 	bic.w	r1, r1, r5
3418404e:	fa03 f30e 	lsl.w	r3, r3, lr
34184052:	430b      	orrs	r3, r1
34184054:	f84c 3006 	str.w	r3, [ip, r6]
34184058:	0591      	lsls	r1, r2, #22
3418405a:	d520      	bpl.n	3418409e <HAL_RCCEx_PeriphCLKConfig+0xb3a>
3418405c:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
34184060:	49a8      	ldr	r1, [pc, #672]	@ (34184304 <HAL_RCCEx_PeriphCLKConfig+0xda0>)
34184062:	428b      	cmp	r3, r1
34184064:	f000 8372 	beq.w	3418474c <HAL_RCCEx_PeriphCLKConfig+0x11e8>
34184068:	49a7      	ldr	r1, [pc, #668]	@ (34184308 <HAL_RCCEx_PeriphCLKConfig+0xda4>)
3418406a:	428b      	cmp	r3, r1
3418406c:	f001 809e 	beq.w	341851ac <HAL_RCCEx_PeriphCLKConfig+0x1c48>
34184070:	49a6      	ldr	r1, [pc, #664]	@ (3418430c <HAL_RCCEx_PeriphCLKConfig+0xda8>)
34184072:	428b      	cmp	r3, r1
34184074:	f000 8340 	beq.w	341846f8 <HAL_RCCEx_PeriphCLKConfig+0x1194>
34184078:	4e9e      	ldr	r6, [pc, #632]	@ (341842f4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418407a:	fa5f fc83 	uxtb.w	ip, r3
3418407e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184082:	f85c 1006 	ldr.w	r1, [ip, r6]
34184086:	0e1d      	lsrs	r5, r3, #24
34184088:	fa05 f50e 	lsl.w	r5, r5, lr
3418408c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184090:	ea21 0105 	bic.w	r1, r1, r5
34184094:	fa03 f30e 	lsl.w	r3, r3, lr
34184098:	430b      	orrs	r3, r1
3418409a:	f84c 3006 	str.w	r3, [ip, r6]
3418409e:	0553      	lsls	r3, r2, #21
341840a0:	d520      	bpl.n	341840e4 <HAL_RCCEx_PeriphCLKConfig+0xb80>
341840a2:	f8d4 3158 	ldr.w	r3, [r4, #344]	@ 0x158
341840a6:	499a      	ldr	r1, [pc, #616]	@ (34184310 <HAL_RCCEx_PeriphCLKConfig+0xdac>)
341840a8:	428b      	cmp	r3, r1
341840aa:	f000 86b1 	beq.w	34184e10 <HAL_RCCEx_PeriphCLKConfig+0x18ac>
341840ae:	4999      	ldr	r1, [pc, #612]	@ (34184314 <HAL_RCCEx_PeriphCLKConfig+0xdb0>)
341840b0:	428b      	cmp	r3, r1
341840b2:	f000 8768 	beq.w	34184f86 <HAL_RCCEx_PeriphCLKConfig+0x1a22>
341840b6:	4998      	ldr	r1, [pc, #608]	@ (34184318 <HAL_RCCEx_PeriphCLKConfig+0xdb4>)
341840b8:	428b      	cmp	r3, r1
341840ba:	f000 8313 	beq.w	341846e4 <HAL_RCCEx_PeriphCLKConfig+0x1180>
341840be:	4e8d      	ldr	r6, [pc, #564]	@ (341842f4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341840c0:	fa5f fc83 	uxtb.w	ip, r3
341840c4:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341840c8:	f85c 1006 	ldr.w	r1, [ip, r6]
341840cc:	0e1d      	lsrs	r5, r3, #24
341840ce:	fa05 f50e 	lsl.w	r5, r5, lr
341840d2:	f3c3 4307 	ubfx	r3, r3, #16, #8
341840d6:	ea21 0105 	bic.w	r1, r1, r5
341840da:	fa03 f30e 	lsl.w	r3, r3, lr
341840de:	430b      	orrs	r3, r1
341840e0:	f84c 3006 	str.w	r3, [ip, r6]
341840e4:	0517      	lsls	r7, r2, #20
341840e6:	d520      	bpl.n	3418412a <HAL_RCCEx_PeriphCLKConfig+0xbc6>
341840e8:	f8d4 315c 	ldr.w	r3, [r4, #348]	@ 0x15c
341840ec:	498b      	ldr	r1, [pc, #556]	@ (3418431c <HAL_RCCEx_PeriphCLKConfig+0xdb8>)
341840ee:	428b      	cmp	r3, r1
341840f0:	f000 85b9 	beq.w	34184c66 <HAL_RCCEx_PeriphCLKConfig+0x1702>
341840f4:	498a      	ldr	r1, [pc, #552]	@ (34184320 <HAL_RCCEx_PeriphCLKConfig+0xdbc>)
341840f6:	428b      	cmp	r3, r1
341840f8:	f001 817d 	beq.w	341853f6 <HAL_RCCEx_PeriphCLKConfig+0x1e92>
341840fc:	4989      	ldr	r1, [pc, #548]	@ (34184324 <HAL_RCCEx_PeriphCLKConfig+0xdc0>)
341840fe:	428b      	cmp	r3, r1
34184100:	f000 8304 	beq.w	3418470c <HAL_RCCEx_PeriphCLKConfig+0x11a8>
34184104:	4e7b      	ldr	r6, [pc, #492]	@ (341842f4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184106:	fa5f fc83 	uxtb.w	ip, r3
3418410a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418410e:	f85c 1006 	ldr.w	r1, [ip, r6]
34184112:	0e1d      	lsrs	r5, r3, #24
34184114:	fa05 f50e 	lsl.w	r5, r5, lr
34184118:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418411c:	ea21 0105 	bic.w	r1, r1, r5
34184120:	fa03 f30e 	lsl.w	r3, r3, lr
34184124:	430b      	orrs	r3, r1
34184126:	f84c 3006 	str.w	r3, [ip, r6]
3418412a:	04d6      	lsls	r6, r2, #19
3418412c:	d520      	bpl.n	34184170 <HAL_RCCEx_PeriphCLKConfig+0xc0c>
3418412e:	f8d4 3160 	ldr.w	r3, [r4, #352]	@ 0x160
34184132:	497d      	ldr	r1, [pc, #500]	@ (34184328 <HAL_RCCEx_PeriphCLKConfig+0xdc4>)
34184134:	428b      	cmp	r3, r1
34184136:	f000 86be 	beq.w	34184eb6 <HAL_RCCEx_PeriphCLKConfig+0x1952>
3418413a:	497c      	ldr	r1, [pc, #496]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xdc8>)
3418413c:	428b      	cmp	r3, r1
3418413e:	f000 8737 	beq.w	34184fb0 <HAL_RCCEx_PeriphCLKConfig+0x1a4c>
34184142:	497b      	ldr	r1, [pc, #492]	@ (34184330 <HAL_RCCEx_PeriphCLKConfig+0xdcc>)
34184144:	428b      	cmp	r3, r1
34184146:	f000 82c8 	beq.w	341846da <HAL_RCCEx_PeriphCLKConfig+0x1176>
3418414a:	4e6a      	ldr	r6, [pc, #424]	@ (341842f4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418414c:	fa5f fc83 	uxtb.w	ip, r3
34184150:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184154:	f85c 1006 	ldr.w	r1, [ip, r6]
34184158:	0e1d      	lsrs	r5, r3, #24
3418415a:	fa05 f50e 	lsl.w	r5, r5, lr
3418415e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184162:	ea21 0105 	bic.w	r1, r1, r5
34184166:	fa03 f30e 	lsl.w	r3, r3, lr
3418416a:	430b      	orrs	r3, r1
3418416c:	f84c 3006 	str.w	r3, [ip, r6]
34184170:	0495      	lsls	r5, r2, #18
34184172:	d520      	bpl.n	341841b6 <HAL_RCCEx_PeriphCLKConfig+0xc52>
34184174:	f8d4 3164 	ldr.w	r3, [r4, #356]	@ 0x164
34184178:	496e      	ldr	r1, [pc, #440]	@ (34184334 <HAL_RCCEx_PeriphCLKConfig+0xdd0>)
3418417a:	428b      	cmp	r3, r1
3418417c:	f000 82fa 	beq.w	34184774 <HAL_RCCEx_PeriphCLKConfig+0x1210>
34184180:	496d      	ldr	r1, [pc, #436]	@ (34184338 <HAL_RCCEx_PeriphCLKConfig+0xdd4>)
34184182:	428b      	cmp	r3, r1
34184184:	f001 814c 	beq.w	34185420 <HAL_RCCEx_PeriphCLKConfig+0x1ebc>
34184188:	496c      	ldr	r1, [pc, #432]	@ (3418433c <HAL_RCCEx_PeriphCLKConfig+0xdd8>)
3418418a:	428b      	cmp	r3, r1
3418418c:	f000 82b9 	beq.w	34184702 <HAL_RCCEx_PeriphCLKConfig+0x119e>
34184190:	4e58      	ldr	r6, [pc, #352]	@ (341842f4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184192:	fa5f fc83 	uxtb.w	ip, r3
34184196:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418419a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418419e:	0e1d      	lsrs	r5, r3, #24
341841a0:	fa05 f50e 	lsl.w	r5, r5, lr
341841a4:	f3c3 4307 	ubfx	r3, r3, #16, #8
341841a8:	ea21 0105 	bic.w	r1, r1, r5
341841ac:	fa03 f30e 	lsl.w	r3, r3, lr
341841b0:	430b      	orrs	r3, r1
341841b2:	f84c 3006 	str.w	r3, [ip, r6]
341841b6:	0450      	lsls	r0, r2, #17
341841b8:	d520      	bpl.n	341841fc <HAL_RCCEx_PeriphCLKConfig+0xc98>
341841ba:	f8d4 3168 	ldr.w	r3, [r4, #360]	@ 0x168
341841be:	4960      	ldr	r1, [pc, #384]	@ (34184340 <HAL_RCCEx_PeriphCLKConfig+0xddc>)
341841c0:	428b      	cmp	r3, r1
341841c2:	f000 8610 	beq.w	34184de6 <HAL_RCCEx_PeriphCLKConfig+0x1882>
341841c6:	495f      	ldr	r1, [pc, #380]	@ (34184344 <HAL_RCCEx_PeriphCLKConfig+0xde0>)
341841c8:	428b      	cmp	r3, r1
341841ca:	f000 87da 	beq.w	34185182 <HAL_RCCEx_PeriphCLKConfig+0x1c1e>
341841ce:	495e      	ldr	r1, [pc, #376]	@ (34184348 <HAL_RCCEx_PeriphCLKConfig+0xde4>)
341841d0:	428b      	cmp	r3, r1
341841d2:	f000 828c 	beq.w	341846ee <HAL_RCCEx_PeriphCLKConfig+0x118a>
341841d6:	4e47      	ldr	r6, [pc, #284]	@ (341842f4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341841d8:	fa5f fc83 	uxtb.w	ip, r3
341841dc:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341841e0:	f85c 1006 	ldr.w	r1, [ip, r6]
341841e4:	0e1d      	lsrs	r5, r3, #24
341841e6:	fa05 f50e 	lsl.w	r5, r5, lr
341841ea:	f3c3 4307 	ubfx	r3, r3, #16, #8
341841ee:	ea21 0105 	bic.w	r1, r1, r5
341841f2:	fa03 f30e 	lsl.w	r3, r3, lr
341841f6:	430b      	orrs	r3, r1
341841f8:	f84c 3006 	str.w	r3, [ip, r6]
341841fc:	0411      	lsls	r1, r2, #16
341841fe:	d520      	bpl.n	34184242 <HAL_RCCEx_PeriphCLKConfig+0xcde>
34184200:	f8d4 316c 	ldr.w	r3, [r4, #364]	@ 0x16c
34184204:	4951      	ldr	r1, [pc, #324]	@ (3418434c <HAL_RCCEx_PeriphCLKConfig+0xde8>)
34184206:	428b      	cmp	r3, r1
34184208:	f000 8518 	beq.w	34184c3c <HAL_RCCEx_PeriphCLKConfig+0x16d8>
3418420c:	4950      	ldr	r1, [pc, #320]	@ (34184350 <HAL_RCCEx_PeriphCLKConfig+0xdec>)
3418420e:	428b      	cmp	r3, r1
34184210:	f000 8736 	beq.w	34185080 <HAL_RCCEx_PeriphCLKConfig+0x1b1c>
34184214:	494f      	ldr	r1, [pc, #316]	@ (34184354 <HAL_RCCEx_PeriphCLKConfig+0xdf0>)
34184216:	428b      	cmp	r3, r1
34184218:	f000 827d 	beq.w	34184716 <HAL_RCCEx_PeriphCLKConfig+0x11b2>
3418421c:	4e35      	ldr	r6, [pc, #212]	@ (341842f4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418421e:	fa5f fc83 	uxtb.w	ip, r3
34184222:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184226:	f85c 1006 	ldr.w	r1, [ip, r6]
3418422a:	0e1d      	lsrs	r5, r3, #24
3418422c:	fa05 f50e 	lsl.w	r5, r5, lr
34184230:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184234:	ea21 0105 	bic.w	r1, r1, r5
34184238:	fa03 f30e 	lsl.w	r3, r3, lr
3418423c:	430b      	orrs	r3, r1
3418423e:	f84c 3006 	str.w	r3, [ip, r6]
34184242:	03d3      	lsls	r3, r2, #15
34184244:	d520      	bpl.n	34184288 <HAL_RCCEx_PeriphCLKConfig+0xd24>
34184246:	f8d4 3170 	ldr.w	r3, [r4, #368]	@ 0x170
3418424a:	4943      	ldr	r1, [pc, #268]	@ (34184358 <HAL_RCCEx_PeriphCLKConfig+0xdf4>)
3418424c:	428b      	cmp	r3, r1
3418424e:	f000 834b 	beq.w	341848e8 <HAL_RCCEx_PeriphCLKConfig+0x1384>
34184252:	4942      	ldr	r1, [pc, #264]	@ (3418435c <HAL_RCCEx_PeriphCLKConfig+0xdf8>)
34184254:	428b      	cmp	r3, r1
34184256:	f000 8728 	beq.w	341850aa <HAL_RCCEx_PeriphCLKConfig+0x1b46>
3418425a:	4941      	ldr	r1, [pc, #260]	@ (34184360 <HAL_RCCEx_PeriphCLKConfig+0xdfc>)
3418425c:	428b      	cmp	r3, r1
3418425e:	f000 825f 	beq.w	34184720 <HAL_RCCEx_PeriphCLKConfig+0x11bc>
34184262:	4e24      	ldr	r6, [pc, #144]	@ (341842f4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184264:	fa5f fc83 	uxtb.w	ip, r3
34184268:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418426c:	f85c 1006 	ldr.w	r1, [ip, r6]
34184270:	0e1d      	lsrs	r5, r3, #24
34184272:	fa05 f50e 	lsl.w	r5, r5, lr
34184276:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418427a:	ea21 0105 	bic.w	r1, r1, r5
3418427e:	fa03 f30e 	lsl.w	r3, r3, lr
34184282:	430b      	orrs	r3, r1
34184284:	f84c 3006 	str.w	r3, [ip, r6]
34184288:	0397      	lsls	r7, r2, #14
3418428a:	d520      	bpl.n	341842ce <HAL_RCCEx_PeriphCLKConfig+0xd6a>
3418428c:	f8d4 3174 	ldr.w	r3, [r4, #372]	@ 0x174
34184290:	4934      	ldr	r1, [pc, #208]	@ (34184364 <HAL_RCCEx_PeriphCLKConfig+0xe00>)
34184292:	428b      	cmp	r3, r1
34184294:	f000 84fc 	beq.w	34184c90 <HAL_RCCEx_PeriphCLKConfig+0x172c>
34184298:	4933      	ldr	r1, [pc, #204]	@ (34184368 <HAL_RCCEx_PeriphCLKConfig+0xe04>)
3418429a:	428b      	cmp	r3, r1
3418429c:	f000 87c5 	beq.w	3418522a <HAL_RCCEx_PeriphCLKConfig+0x1cc6>
341842a0:	4932      	ldr	r1, [pc, #200]	@ (3418436c <HAL_RCCEx_PeriphCLKConfig+0xe08>)
341842a2:	428b      	cmp	r3, r1
341842a4:	f000 8241 	beq.w	3418472a <HAL_RCCEx_PeriphCLKConfig+0x11c6>
341842a8:	4e12      	ldr	r6, [pc, #72]	@ (341842f4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341842aa:	fa5f fc83 	uxtb.w	ip, r3
341842ae:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341842b2:	f85c 1006 	ldr.w	r1, [ip, r6]
341842b6:	0e1d      	lsrs	r5, r3, #24
341842b8:	fa05 f50e 	lsl.w	r5, r5, lr
341842bc:	f3c3 4307 	ubfx	r3, r3, #16, #8
341842c0:	ea21 0105 	bic.w	r1, r1, r5
341842c4:	fa03 f30e 	lsl.w	r3, r3, lr
341842c8:	430b      	orrs	r3, r1
341842ca:	f84c 3006 	str.w	r3, [ip, r6]
341842ce:	0356      	lsls	r6, r2, #13
341842d0:	d575      	bpl.n	341843be <HAL_RCCEx_PeriphCLKConfig+0xe5a>
341842d2:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
341842d6:	4926      	ldr	r1, [pc, #152]	@ (34184370 <HAL_RCCEx_PeriphCLKConfig+0xe0c>)
341842d8:	428b      	cmp	r3, r1
341842da:	f000 84ee 	beq.w	34184cba <HAL_RCCEx_PeriphCLKConfig+0x1756>
341842de:	4925      	ldr	r1, [pc, #148]	@ (34184374 <HAL_RCCEx_PeriphCLKConfig+0xe10>)
341842e0:	428b      	cmp	r3, r1
341842e2:	d14d      	bne.n	34184380 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
341842e4:	e048      	b.n	34184378 <HAL_RCCEx_PeriphCLKConfig+0xe14>
341842e6:	bf00      	nop
341842e8:	07021820 	.word	0x07021820
341842ec:	07031820 	.word	0x07031820
341842f0:	07011820 	.word	0x07011820
341842f4:	56028144 	.word	0x56028144
341842f8:	07020030 	.word	0x07020030
341842fc:	07030030 	.word	0x07030030
34184300:	07010030 	.word	0x07010030
34184304:	07020430 	.word	0x07020430
34184308:	07030430 	.word	0x07030430
3418430c:	07010430 	.word	0x07010430
34184310:	07020830 	.word	0x07020830
34184314:	07030830 	.word	0x07030830
34184318:	07010830 	.word	0x07010830
3418431c:	07020c30 	.word	0x07020c30
34184320:	07030c30 	.word	0x07030c30
34184324:	07010c30 	.word	0x07010c30
34184328:	07021030 	.word	0x07021030
3418432c:	07031030 	.word	0x07031030
34184330:	07011030 	.word	0x07011030
34184334:	07021430 	.word	0x07021430
34184338:	07031430 	.word	0x07031430
3418433c:	07011430 	.word	0x07011430
34184340:	07021830 	.word	0x07021830
34184344:	07031830 	.word	0x07031830
34184348:	07011830 	.word	0x07011830
3418434c:	07021c30 	.word	0x07021c30
34184350:	07031c30 	.word	0x07031c30
34184354:	07011c30 	.word	0x07011c30
34184358:	07020034 	.word	0x07020034
3418435c:	07030034 	.word	0x07030034
34184360:	07010034 	.word	0x07010034
34184364:	07020434 	.word	0x07020434
34184368:	07030434 	.word	0x07030434
3418436c:	07010434 	.word	0x07010434
34184370:	03020c14 	.word	0x03020c14
34184374:	03010c14 	.word	0x03010c14
34184378:	2540      	movs	r5, #64	@ 0x40
3418437a:	49d0      	ldr	r1, [pc, #832]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418437c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184380:	4ecf      	ldr	r6, [pc, #828]	@ (341846c0 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34184382:	fa5f fc83 	uxtb.w	ip, r3
34184386:	f85c 1006 	ldr.w	r1, [ip, r6]
3418438a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418438e:	f3c3 6506 	ubfx	r5, r3, #24, #7
34184392:	fa05 f50e 	lsl.w	r5, r5, lr
34184396:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418439a:	ea21 0105 	bic.w	r1, r1, r5
3418439e:	fa03 f30e 	lsl.w	r3, r3, lr
341843a2:	430b      	orrs	r3, r1
341843a4:	f84c 3006 	str.w	r3, [ip, r6]
341843a8:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
341843ac:	49c3      	ldr	r1, [pc, #780]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843ae:	2b00      	cmp	r3, #0
341843b0:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
341843b2:	bfb4      	ite	lt
341843b4:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
341843b8:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
341843bc:	654b      	str	r3, [r1, #84]	@ 0x54
341843be:	02d5      	lsls	r5, r2, #11
341843c0:	d52b      	bpl.n	3418441a <HAL_RCCEx_PeriphCLKConfig+0xeb6>
341843c2:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
341843c6:	49bf      	ldr	r1, [pc, #764]	@ (341846c4 <HAL_RCCEx_PeriphCLKConfig+0x1160>)
341843c8:	428b      	cmp	r3, r1
341843ca:	f000 848b 	beq.w	34184ce4 <HAL_RCCEx_PeriphCLKConfig+0x1780>
341843ce:	49be      	ldr	r1, [pc, #760]	@ (341846c8 <HAL_RCCEx_PeriphCLKConfig+0x1164>)
341843d0:	428b      	cmp	r3, r1
341843d2:	d103      	bne.n	341843dc <HAL_RCCEx_PeriphCLKConfig+0xe78>
341843d4:	2540      	movs	r5, #64	@ 0x40
341843d6:	49b9      	ldr	r1, [pc, #740]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843d8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341843dc:	4eb8      	ldr	r6, [pc, #736]	@ (341846c0 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
341843de:	fa5f fc83 	uxtb.w	ip, r3
341843e2:	f85c 1006 	ldr.w	r1, [ip, r6]
341843e6:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341843ea:	f3c3 6506 	ubfx	r5, r3, #24, #7
341843ee:	fa05 f50e 	lsl.w	r5, r5, lr
341843f2:	f3c3 4307 	ubfx	r3, r3, #16, #8
341843f6:	ea21 0105 	bic.w	r1, r1, r5
341843fa:	fa03 f30e 	lsl.w	r3, r3, lr
341843fe:	430b      	orrs	r3, r1
34184400:	f84c 3006 	str.w	r3, [ip, r6]
34184404:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34184408:	49ac      	ldr	r1, [pc, #688]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418440a:	2b00      	cmp	r3, #0
3418440c:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
3418440e:	bfb4      	ite	lt
34184410:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34184414:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34184418:	654b      	str	r3, [r1, #84]	@ 0x54
3418441a:	0310      	lsls	r0, r2, #12
3418441c:	d520      	bpl.n	34184460 <HAL_RCCEx_PeriphCLKConfig+0xefc>
3418441e:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34184422:	4ea7      	ldr	r6, [pc, #668]	@ (341846c0 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34184424:	fa5f fc83 	uxtb.w	ip, r3
34184428:	f85c 1006 	ldr.w	r1, [ip, r6]
3418442c:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184430:	f3c3 6506 	ubfx	r5, r3, #24, #7
34184434:	fa05 f50e 	lsl.w	r5, r5, lr
34184438:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418443c:	ea21 0105 	bic.w	r1, r1, r5
34184440:	fa03 f30e 	lsl.w	r3, r3, lr
34184444:	430b      	orrs	r3, r1
34184446:	f84c 3006 	str.w	r3, [ip, r6]
3418444a:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
3418444e:	499b      	ldr	r1, [pc, #620]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184450:	2b00      	cmp	r3, #0
34184452:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34184454:	bfb4      	ite	lt
34184456:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
3418445a:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
3418445e:	654b      	str	r3, [r1, #84]	@ 0x54
34184460:	0291      	lsls	r1, r2, #10
34184462:	d520      	bpl.n	341844a6 <HAL_RCCEx_PeriphCLKConfig+0xf42>
34184464:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34184468:	4e95      	ldr	r6, [pc, #596]	@ (341846c0 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
3418446a:	fa5f fc83 	uxtb.w	ip, r3
3418446e:	f85c 1006 	ldr.w	r1, [ip, r6]
34184472:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184476:	f3c3 6506 	ubfx	r5, r3, #24, #7
3418447a:	fa05 f50e 	lsl.w	r5, r5, lr
3418447e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184482:	ea21 0105 	bic.w	r1, r1, r5
34184486:	fa03 f30e 	lsl.w	r3, r3, lr
3418448a:	430b      	orrs	r3, r1
3418448c:	f84c 3006 	str.w	r3, [ip, r6]
34184490:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34184494:	4989      	ldr	r1, [pc, #548]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184496:	2b00      	cmp	r3, #0
34184498:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
3418449a:	bfb4      	ite	lt
3418449c:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
341844a0:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
341844a4:	654b      	str	r3, [r1, #84]	@ 0x54
341844a6:	0613      	lsls	r3, r2, #24
341844a8:	d508      	bpl.n	341844bc <HAL_RCCEx_PeriphCLKConfig+0xf58>
341844aa:	4a84      	ldr	r2, [pc, #528]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341844ac:	f8d4 118c 	ldr.w	r1, [r4, #396]	@ 0x18c
341844b0:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341844b2:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
341844b6:	ea43 6301 	orr.w	r3, r3, r1, lsl #24
341844ba:	6253      	str	r3, [r2, #36]	@ 0x24
341844bc:	4640      	mov	r0, r8
341844be:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
341844c2:	f400 7540 	and.w	r5, r0, #768	@ 0x300
341844c6:	428d      	cmp	r5, r1
341844c8:	f43f a85e 	beq.w	34183588 <HAL_RCCEx_PeriphCLKConfig+0x24>
341844cc:	497f      	ldr	r1, [pc, #508]	@ (341846cc <HAL_RCCEx_PeriphCLKConfig+0x1168>)
341844ce:	6acd      	ldr	r5, [r1, #44]	@ 0x2c
341844d0:	f045 0501 	orr.w	r5, r5, #1
341844d4:	62cd      	str	r5, [r1, #44]	@ 0x2c
341844d6:	6ac9      	ldr	r1, [r1, #44]	@ 0x2c
341844d8:	07cd      	lsls	r5, r1, #31
341844da:	f53f a855 	bmi.w	34183588 <HAL_RCCEx_PeriphCLKConfig+0x24>
341844de:	f04f 0801 	mov.w	r8, #1
341844e2:	f7ff b865 	b.w	341835b0 <HAL_RCCEx_PeriphCLKConfig+0x4c>
341844e6:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341844ea:	4d74      	ldr	r5, [pc, #464]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341844ec:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341844ee:	f8d5 10e8 	ldr.w	r1, [r5, #232]	@ 0xe8
341844f2:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341844f4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844f8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844fc:	3f01      	subs	r7, #1
341844fe:	4301      	orrs	r1, r0
34184500:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184504:	f8c5 10e8 	str.w	r1, [r5, #232]	@ 0xe8
34184508:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
3418450c:	f7ff b873 	b.w	341835f6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34184510:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184514:	4d69      	ldr	r5, [pc, #420]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184516:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184518:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
3418451c:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418451e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184522:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184526:	3f01      	subs	r7, #1
34184528:	4301      	orrs	r1, r0
3418452a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418452e:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34184532:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34184536:	f7ff b85e 	b.w	341835f6 <HAL_RCCEx_PeriphCLKConfig+0x92>
3418453a:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
3418453e:	4d5f      	ldr	r5, [pc, #380]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184540:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
34184544:	f8d5 1110 	ldr.w	r1, [r5, #272]	@ 0x110
34184548:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
3418454c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184550:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184554:	3f01      	subs	r7, #1
34184556:	4301      	orrs	r1, r0
34184558:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418455c:	f8c5 1110 	str.w	r1, [r5, #272]	@ 0x110
34184560:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34184564:	f7ff b847 	b.w	341835f6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34184568:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
3418456c:	4d53      	ldr	r5, [pc, #332]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418456e:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
34184572:	f8d5 110c 	ldr.w	r1, [r5, #268]	@ 0x10c
34184576:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
3418457a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418457e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184582:	3f01      	subs	r7, #1
34184584:	4301      	orrs	r1, r0
34184586:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418458a:	f8c5 110c 	str.w	r1, [r5, #268]	@ 0x10c
3418458e:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34184592:	f7ff b830 	b.w	341835f6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34184596:	2640      	movs	r6, #64	@ 0x40
34184598:	4d48      	ldr	r5, [pc, #288]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418459a:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418459e:	f7ff b9eb 	b.w	34183978 <HAL_RCCEx_PeriphCLKConfig+0x414>
341845a2:	2640      	movs	r6, #64	@ 0x40
341845a4:	4d45      	ldr	r5, [pc, #276]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845a6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341845aa:	f7ff ba69 	b.w	34183a80 <HAL_RCCEx_PeriphCLKConfig+0x51c>
341845ae:	2640      	movs	r6, #64	@ 0x40
341845b0:	4d42      	ldr	r5, [pc, #264]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845b2:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341845b6:	f7ff ba21 	b.w	341839fc <HAL_RCCEx_PeriphCLKConfig+0x498>
341845ba:	2640      	movs	r6, #64	@ 0x40
341845bc:	4d3f      	ldr	r5, [pc, #252]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845be:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341845c2:	f7ff b9fa 	b.w	341839ba <HAL_RCCEx_PeriphCLKConfig+0x456>
341845c6:	2640      	movs	r6, #64	@ 0x40
341845c8:	4d3c      	ldr	r5, [pc, #240]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845ca:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341845ce:	f7ff b8a2 	b.w	34183716 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
341845d2:	2640      	movs	r6, #64	@ 0x40
341845d4:	4d39      	ldr	r5, [pc, #228]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845d6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341845da:	f7ff b866 	b.w	341836aa <HAL_RCCEx_PeriphCLKConfig+0x146>
341845de:	2640      	movs	r6, #64	@ 0x40
341845e0:	4936      	ldr	r1, [pc, #216]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845e2:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341845e6:	f7ff b8d5 	b.w	34183794 <HAL_RCCEx_PeriphCLKConfig+0x230>
341845ea:	2640      	movs	r6, #64	@ 0x40
341845ec:	4d33      	ldr	r5, [pc, #204]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845ee:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341845f2:	f7ff ba66 	b.w	34183ac2 <HAL_RCCEx_PeriphCLKConfig+0x55e>
341845f6:	2640      	movs	r6, #64	@ 0x40
341845f8:	4d30      	ldr	r5, [pc, #192]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845fa:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341845fe:	f7ff b812 	b.w	34183626 <HAL_RCCEx_PeriphCLKConfig+0xc2>
34184602:	2640      	movs	r6, #64	@ 0x40
34184604:	4d2d      	ldr	r5, [pc, #180]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184606:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418460a:	f7ff b82d 	b.w	34183668 <HAL_RCCEx_PeriphCLKConfig+0x104>
3418460e:	2640      	movs	r6, #64	@ 0x40
34184610:	4d2a      	ldr	r5, [pc, #168]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184612:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184616:	f7ff b89f 	b.w	34183758 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
3418461a:	2640      	movs	r6, #64	@ 0x40
3418461c:	4d27      	ldr	r5, [pc, #156]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418461e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184622:	f7ff ba0c 	b.w	34183a3e <HAL_RCCEx_PeriphCLKConfig+0x4da>
34184626:	2640      	movs	r6, #64	@ 0x40
34184628:	4924      	ldr	r1, [pc, #144]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418462a:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418462e:	f7ff b85a 	b.w	341836e6 <HAL_RCCEx_PeriphCLKConfig+0x182>
34184632:	2640      	movs	r6, #64	@ 0x40
34184634:	4921      	ldr	r1, [pc, #132]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184636:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418463a:	f7ff b8c8 	b.w	341837ce <HAL_RCCEx_PeriphCLKConfig+0x26a>
3418463e:	2540      	movs	r5, #64	@ 0x40
34184640:	491e      	ldr	r1, [pc, #120]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184642:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184646:	f7ff bbb9 	b.w	34183dbc <HAL_RCCEx_PeriphCLKConfig+0x858>
3418464a:	2540      	movs	r5, #64	@ 0x40
3418464c:	491b      	ldr	r1, [pc, #108]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418464e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184652:	e431      	b.n	34183eb8 <HAL_RCCEx_PeriphCLKConfig+0x954>
34184654:	2540      	movs	r5, #64	@ 0x40
34184656:	4919      	ldr	r1, [pc, #100]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184658:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418465c:	f7ff bbe6 	b.w	34183e2c <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34184660:	2540      	movs	r5, #64	@ 0x40
34184662:	4916      	ldr	r1, [pc, #88]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184664:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184668:	e46c      	b.n	34183f44 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
3418466a:	2540      	movs	r5, #64	@ 0x40
3418466c:	4b13      	ldr	r3, [pc, #76]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418466e:	f8c3 5a48 	str.w	r5, [r3, #2632]	@ 0xa48
34184672:	f7ff bbc3 	b.w	34183dfc <HAL_RCCEx_PeriphCLKConfig+0x898>
34184676:	2640      	movs	r6, #64	@ 0x40
34184678:	4910      	ldr	r1, [pc, #64]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418467a:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418467e:	f7ff bb4c 	b.w	34183d1a <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34184682:	2540      	movs	r5, #64	@ 0x40
34184684:	490d      	ldr	r1, [pc, #52]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184686:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418468a:	e438      	b.n	34183efe <HAL_RCCEx_PeriphCLKConfig+0x99a>
3418468c:	2640      	movs	r6, #64	@ 0x40
3418468e:	490b      	ldr	r1, [pc, #44]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184690:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34184694:	f7ff bb12 	b.w	34183cbc <HAL_RCCEx_PeriphCLKConfig+0x758>
34184698:	2540      	movs	r5, #64	@ 0x40
3418469a:	4908      	ldr	r1, [pc, #32]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418469c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341846a0:	f7ff bbe7 	b.w	34183e72 <HAL_RCCEx_PeriphCLKConfig+0x90e>
341846a4:	2640      	movs	r6, #64	@ 0x40
341846a6:	4d05      	ldr	r5, [pc, #20]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846a8:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341846ac:	f7ff bb62 	b.w	34183d74 <HAL_RCCEx_PeriphCLKConfig+0x810>
341846b0:	2540      	movs	r5, #64	@ 0x40
341846b2:	4902      	ldr	r1, [pc, #8]	@ (341846bc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846b4:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341846b8:	e498      	b.n	34183fec <HAL_RCCEx_PeriphCLKConfig+0xa88>
341846ba:	bf00      	nop
341846bc:	56028000 	.word	0x56028000
341846c0:	56028144 	.word	0x56028144
341846c4:	03021414 	.word	0x03021414
341846c8:	03011414 	.word	0x03011414
341846cc:	56024800 	.word	0x56024800
341846d0:	2540      	movs	r5, #64	@ 0x40
341846d2:	49cf      	ldr	r1, [pc, #828]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341846d4:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341846d8:	e4ab      	b.n	34184032 <HAL_RCCEx_PeriphCLKConfig+0xace>
341846da:	2540      	movs	r5, #64	@ 0x40
341846dc:	49cc      	ldr	r1, [pc, #816]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341846de:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341846e2:	e532      	b.n	3418414a <HAL_RCCEx_PeriphCLKConfig+0xbe6>
341846e4:	2540      	movs	r5, #64	@ 0x40
341846e6:	49ca      	ldr	r1, [pc, #808]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341846e8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341846ec:	e4e7      	b.n	341840be <HAL_RCCEx_PeriphCLKConfig+0xb5a>
341846ee:	2540      	movs	r5, #64	@ 0x40
341846f0:	49c7      	ldr	r1, [pc, #796]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341846f2:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341846f6:	e56e      	b.n	341841d6 <HAL_RCCEx_PeriphCLKConfig+0xc72>
341846f8:	2540      	movs	r5, #64	@ 0x40
341846fa:	49c5      	ldr	r1, [pc, #788]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341846fc:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184700:	e4ba      	b.n	34184078 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34184702:	2540      	movs	r5, #64	@ 0x40
34184704:	49c2      	ldr	r1, [pc, #776]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184706:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418470a:	e541      	b.n	34184190 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
3418470c:	2540      	movs	r5, #64	@ 0x40
3418470e:	49c0      	ldr	r1, [pc, #768]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184710:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184714:	e4f6      	b.n	34184104 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184716:	2540      	movs	r5, #64	@ 0x40
34184718:	49bd      	ldr	r1, [pc, #756]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418471a:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418471e:	e57d      	b.n	3418421c <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34184720:	2540      	movs	r5, #64	@ 0x40
34184722:	49bb      	ldr	r1, [pc, #748]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184724:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184728:	e59b      	b.n	34184262 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
3418472a:	2540      	movs	r5, #64	@ 0x40
3418472c:	49b8      	ldr	r1, [pc, #736]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418472e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184732:	e5b9      	b.n	341842a8 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34184734:	4db6      	ldr	r5, [pc, #728]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184736:	f420 7040 	bic.w	r0, r0, #768	@ 0x300
3418473a:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
3418473e:	f421 317c 	bic.w	r1, r1, #258048	@ 0x3f000
34184742:	4308      	orrs	r0, r1
34184744:	f8c5 015c 	str.w	r0, [r5, #348]	@ 0x15c
34184748:	f7fe bf28 	b.w	3418359c <HAL_RCCEx_PeriphCLKConfig+0x38>
3418474c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184750:	4daf      	ldr	r5, [pc, #700]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184752:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184754:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184758:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418475a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418475e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184762:	3e01      	subs	r6, #1
34184764:	4301      	orrs	r1, r0
34184766:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418476a:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418476e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184772:	e481      	b.n	34184078 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34184774:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184778:	4da5      	ldr	r5, [pc, #660]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418477a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418477c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184780:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184782:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184786:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418478a:	3e01      	subs	r6, #1
3418478c:	4301      	orrs	r1, r0
3418478e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184792:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184796:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418479a:	e4f9      	b.n	34184190 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
3418479c:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341847a0:	4e9b      	ldr	r6, [pc, #620]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847a2:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341847a4:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341847a8:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341847aa:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341847ae:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341847b2:	3f01      	subs	r7, #1
341847b4:	4305      	orrs	r5, r0
341847b6:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341847ba:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341847be:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341847c2:	f7ff b9fe 	b.w	34183bc2 <HAL_RCCEx_PeriphCLKConfig+0x65e>
341847c6:	2740      	movs	r7, #64	@ 0x40
341847c8:	4d91      	ldr	r5, [pc, #580]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847ca:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
341847cc:	f8d5 30dc 	ldr.w	r3, [r5, #220]	@ 0xdc
341847d0:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341847d2:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
341847d6:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
341847da:	3e01      	subs	r6, #1
341847dc:	4303      	orrs	r3, r0
341847de:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
341847e2:	f8c5 30dc 	str.w	r3, [r5, #220]	@ 0xdc
341847e6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341847ea:	f7ff bb07 	b.w	34183dfc <HAL_RCCEx_PeriphCLKConfig+0x898>
341847ee:	2780      	movs	r7, #128	@ 0x80
341847f0:	4d87      	ldr	r5, [pc, #540]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847f2:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341847f4:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
341847f8:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341847fa:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341847fe:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184802:	3e01      	subs	r6, #1
34184804:	4301      	orrs	r1, r0
34184806:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418480a:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
3418480e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184812:	f7ff bb51 	b.w	34183eb8 <HAL_RCCEx_PeriphCLKConfig+0x954>
34184816:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418481a:	4d7d      	ldr	r5, [pc, #500]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418481c:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418481e:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184822:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184824:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184828:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418482c:	3e01      	subs	r6, #1
3418482e:	4301      	orrs	r1, r0
34184830:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184834:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184838:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418483c:	f7ff bb82 	b.w	34183f44 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34184840:	f04f 0c08 	mov.w	ip, #8
34184844:	4e72      	ldr	r6, [pc, #456]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184846:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184848:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
3418484c:	6a20      	ldr	r0, [r4, #32]
3418484e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184852:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184856:	3f01      	subs	r7, #1
34184858:	4305      	orrs	r5, r0
3418485a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418485e:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184862:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184866:	f7fe bf77 	b.w	34183758 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
3418486a:	f44f 7c00 	mov.w	ip, #512	@ 0x200
3418486e:	4e68      	ldr	r6, [pc, #416]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184870:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184872:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184876:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184878:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418487c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184880:	3f01      	subs	r7, #1
34184882:	4305      	orrs	r5, r0
34184884:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184888:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
3418488c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184890:	f7ff b917 	b.w	34183ac2 <HAL_RCCEx_PeriphCLKConfig+0x55e>
34184894:	f04f 0c04 	mov.w	ip, #4
34184898:	4e5d      	ldr	r6, [pc, #372]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418489a:	69e7      	ldr	r7, [r4, #28]
3418489c:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
341848a0:	69a0      	ldr	r0, [r4, #24]
341848a2:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341848a6:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341848aa:	3f01      	subs	r7, #1
341848ac:	4305      	orrs	r5, r0
341848ae:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341848b2:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
341848b6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341848ba:	f7fe beb4 	b.w	34183626 <HAL_RCCEx_PeriphCLKConfig+0xc2>
341848be:	f04f 0c04 	mov.w	ip, #4
341848c2:	4e53      	ldr	r6, [pc, #332]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341848c4:	69e7      	ldr	r7, [r4, #28]
341848c6:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
341848ca:	69a0      	ldr	r0, [r4, #24]
341848cc:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341848d0:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341848d4:	3f01      	subs	r7, #1
341848d6:	4305      	orrs	r5, r0
341848d8:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341848dc:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
341848e0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341848e4:	f7fe bec0 	b.w	34183668 <HAL_RCCEx_PeriphCLKConfig+0x104>
341848e8:	f44f 7780 	mov.w	r7, #256	@ 0x100
341848ec:	4d48      	ldr	r5, [pc, #288]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341848ee:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341848f0:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341848f4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341848f6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341848fa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341848fe:	3e01      	subs	r6, #1
34184900:	4301      	orrs	r1, r0
34184902:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184906:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418490a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418490e:	e4a8      	b.n	34184262 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34184910:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184914:	4e3e      	ldr	r6, [pc, #248]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184916:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184918:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418491c:	6d20      	ldr	r0, [r4, #80]	@ 0x50
3418491e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184922:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184926:	3f01      	subs	r7, #1
34184928:	4305      	orrs	r5, r0
3418492a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418492e:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184932:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184936:	f7ff b8a3 	b.w	34183a80 <HAL_RCCEx_PeriphCLKConfig+0x51c>
3418493a:	f04f 0c08 	mov.w	ip, #8
3418493e:	4e34      	ldr	r6, [pc, #208]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184940:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184942:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184946:	6a20      	ldr	r0, [r4, #32]
34184948:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418494c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184950:	3f01      	subs	r7, #1
34184952:	4305      	orrs	r5, r0
34184954:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184958:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
3418495c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184960:	f7fe bed9 	b.w	34183716 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34184964:	f04f 0c04 	mov.w	ip, #4
34184968:	4e29      	ldr	r6, [pc, #164]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418496a:	69e7      	ldr	r7, [r4, #28]
3418496c:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34184970:	69a0      	ldr	r0, [r4, #24]
34184972:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184976:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418497a:	3f01      	subs	r7, #1
3418497c:	4305      	orrs	r5, r0
3418497e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184982:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34184986:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418498a:	f7fe be8e 	b.w	341836aa <HAL_RCCEx_PeriphCLKConfig+0x146>
3418498e:	f44f 6c00 	mov.w	ip, #2048	@ 0x800
34184992:	4e1f      	ldr	r6, [pc, #124]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184994:	6e67      	ldr	r7, [r4, #100]	@ 0x64
34184996:	f8d6 10f0 	ldr.w	r1, [r6, #240]	@ 0xf0
3418499a:	6e20      	ldr	r0, [r4, #96]	@ 0x60
3418499c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341849a0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341849a4:	3f01      	subs	r7, #1
341849a6:	4301      	orrs	r1, r0
341849a8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341849ac:	f8c6 10f0 	str.w	r1, [r6, #240]	@ 0xf0
341849b0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849b4:	f7fe bf51 	b.w	3418385a <HAL_RCCEx_PeriphCLKConfig+0x2f6>
341849b8:	f44f 3c80 	mov.w	ip, #65536	@ 0x10000
341849bc:	4e14      	ldr	r6, [pc, #80]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341849be:	f8d4 708c 	ldr.w	r7, [r4, #140]	@ 0x8c
341849c2:	f8d6 1104 	ldr.w	r1, [r6, #260]	@ 0x104
341849c6:	f8d4 0088 	ldr.w	r0, [r4, #136]	@ 0x88
341849ca:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341849ce:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341849d2:	3f01      	subs	r7, #1
341849d4:	4301      	orrs	r1, r0
341849d6:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341849da:	f8c6 1104 	str.w	r1, [r6, #260]	@ 0x104
341849de:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849e2:	f7fe bf23 	b.w	3418382c <HAL_RCCEx_PeriphCLKConfig+0x2c8>
341849e6:	f44f 5c80 	mov.w	ip, #4096	@ 0x1000
341849ea:	4d09      	ldr	r5, [pc, #36]	@ (34184a10 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341849ec:	6ee7      	ldr	r7, [r4, #108]	@ 0x6c
341849ee:	f8d5 10f4 	ldr.w	r1, [r5, #244]	@ 0xf4
341849f2:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
341849f4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341849f8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341849fc:	3f01      	subs	r7, #1
341849fe:	4301      	orrs	r1, r0
34184a00:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184a04:	f8c5 10f4 	str.w	r1, [r5, #244]	@ 0xf4
34184a08:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34184a0c:	f7fe bf82 	b.w	34183914 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34184a10:	56028000 	.word	0x56028000
34184a14:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184a18:	4edc      	ldr	r6, [pc, #880]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184a1a:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184a1c:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184a20:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184a22:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a26:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a2a:	3f01      	subs	r7, #1
34184a2c:	4305      	orrs	r5, r0
34184a2e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a32:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184a36:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a3a:	f7ff b862 	b.w	34183b02 <HAL_RCCEx_PeriphCLKConfig+0x59e>
34184a3e:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184a42:	4ed2      	ldr	r6, [pc, #840]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184a44:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184a46:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184a4a:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184a4c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a50:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a54:	3f01      	subs	r7, #1
34184a56:	4305      	orrs	r5, r0
34184a58:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a5c:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184a60:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a64:	f7fe bf88 	b.w	34183978 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184a68:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184a6c:	4ec7      	ldr	r6, [pc, #796]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184a6e:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184a70:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184a74:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184a76:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a7a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a7e:	3f01      	subs	r7, #1
34184a80:	4305      	orrs	r5, r0
34184a82:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a86:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184a8a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a8e:	f7fe bfb5 	b.w	341839fc <HAL_RCCEx_PeriphCLKConfig+0x498>
34184a92:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184a96:	4ebd      	ldr	r6, [pc, #756]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184a98:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184a9a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184a9e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184aa0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184aa4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184aa8:	3f01      	subs	r7, #1
34184aaa:	4305      	orrs	r5, r0
34184aac:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184ab0:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184ab4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184ab8:	f7ff b863 	b.w	34183b82 <HAL_RCCEx_PeriphCLKConfig+0x61e>
34184abc:	f44f 4c00 	mov.w	ip, #32768	@ 0x8000
34184ac0:	4eb2      	ldr	r6, [pc, #712]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184ac2:	f8d4 7084 	ldr.w	r7, [r4, #132]	@ 0x84
34184ac6:	f8d6 1100 	ldr.w	r1, [r6, #256]	@ 0x100
34184aca:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
34184ace:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ad2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ad6:	3f01      	subs	r7, #1
34184ad8:	4301      	orrs	r1, r0
34184ada:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184ade:	f8c6 1100 	str.w	r1, [r6, #256]	@ 0x100
34184ae2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184ae6:	f7ff b900 	b.w	34183cea <HAL_RCCEx_PeriphCLKConfig+0x786>
34184aea:	2740      	movs	r7, #64	@ 0x40
34184aec:	4da7      	ldr	r5, [pc, #668]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184aee:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
34184af0:	f8d5 10dc 	ldr.w	r1, [r5, #220]	@ 0xdc
34184af4:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184af6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184afa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184afe:	3e01      	subs	r6, #1
34184b00:	4301      	orrs	r1, r0
34184b02:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184b06:	f8c5 10dc 	str.w	r1, [r5, #220]	@ 0xdc
34184b0a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184b0e:	f7ff b955 	b.w	34183dbc <HAL_RCCEx_PeriphCLKConfig+0x858>
34184b12:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184b16:	4e9d      	ldr	r6, [pc, #628]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184b18:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184b1a:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184b1e:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184b20:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b24:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b28:	3f01      	subs	r7, #1
34184b2a:	4305      	orrs	r5, r0
34184b2c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b30:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184b34:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b38:	f7fe bf81 	b.w	34183a3e <HAL_RCCEx_PeriphCLKConfig+0x4da>
34184b3c:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184b40:	4e92      	ldr	r6, [pc, #584]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184b42:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184b44:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184b48:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184b4a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b4e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b52:	3f01      	subs	r7, #1
34184b54:	4301      	orrs	r1, r0
34184b56:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184b5a:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184b5e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b62:	f7fe be34 	b.w	341837ce <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184b66:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184b6a:	4e88      	ldr	r6, [pc, #544]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184b6c:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184b6e:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184b72:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184b74:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b78:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b7c:	3f01      	subs	r7, #1
34184b7e:	4305      	orrs	r5, r0
34184b80:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b84:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184b88:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b8c:	f7fe bfd9 	b.w	34183b42 <HAL_RCCEx_PeriphCLKConfig+0x5de>
34184b90:	f04f 0c04 	mov.w	ip, #4
34184b94:	4e7d      	ldr	r6, [pc, #500]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184b96:	69e7      	ldr	r7, [r4, #28]
34184b98:	f8d6 10cc 	ldr.w	r1, [r6, #204]	@ 0xcc
34184b9c:	69a0      	ldr	r0, [r4, #24]
34184b9e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ba2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ba6:	3f01      	subs	r7, #1
34184ba8:	4301      	orrs	r1, r0
34184baa:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184bae:	f8c6 10cc 	str.w	r1, [r6, #204]	@ 0xcc
34184bb2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184bb6:	f7fe bd96 	b.w	341836e6 <HAL_RCCEx_PeriphCLKConfig+0x182>
34184bba:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
34184bbe:	4e73      	ldr	r6, [pc, #460]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184bc0:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
34184bc4:	f8d6 110c 	ldr.w	r1, [r6, #268]	@ 0x10c
34184bc8:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
34184bcc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184bd0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184bd4:	3f01      	subs	r7, #1
34184bd6:	4301      	orrs	r1, r0
34184bd8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184bdc:	f8c6 110c 	str.w	r1, [r6, #268]	@ 0x10c
34184be0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184be4:	f7fe beb0 	b.w	34183948 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34184be8:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184bec:	4e67      	ldr	r6, [pc, #412]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184bee:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184bf0:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184bf4:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184bf6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184bfa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184bfe:	3f01      	subs	r7, #1
34184c00:	4301      	orrs	r1, r0
34184c02:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184c06:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184c0a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c0e:	f7fe bdc1 	b.w	34183794 <HAL_RCCEx_PeriphCLKConfig+0x230>
34184c12:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184c16:	4e5d      	ldr	r6, [pc, #372]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184c18:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184c1a:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184c1e:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184c20:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184c24:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184c28:	3f01      	subs	r7, #1
34184c2a:	4305      	orrs	r5, r0
34184c2c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184c30:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184c34:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c38:	f7fe bebf 	b.w	341839ba <HAL_RCCEx_PeriphCLKConfig+0x456>
34184c3c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184c40:	4d52      	ldr	r5, [pc, #328]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184c42:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184c44:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184c48:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184c4a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c4e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c52:	3e01      	subs	r6, #1
34184c54:	4301      	orrs	r1, r0
34184c56:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184c5a:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184c5e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184c62:	f7ff badb 	b.w	3418421c <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34184c66:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184c6a:	4d48      	ldr	r5, [pc, #288]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184c6c:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184c6e:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184c72:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184c74:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c78:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c7c:	3e01      	subs	r6, #1
34184c7e:	4301      	orrs	r1, r0
34184c80:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184c84:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184c88:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184c8c:	f7ff ba3a 	b.w	34184104 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184c90:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184c94:	4d3d      	ldr	r5, [pc, #244]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184c96:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184c98:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184c9c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184c9e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ca2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ca6:	3e01      	subs	r6, #1
34184ca8:	4301      	orrs	r1, r0
34184caa:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184cae:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184cb2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184cb6:	f7ff baf7 	b.w	341842a8 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34184cba:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
34184cbe:	4d33      	ldr	r5, [pc, #204]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184cc0:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
34184cc2:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34184cc6:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184cc8:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ccc:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184cd0:	3e01      	subs	r6, #1
34184cd2:	4301      	orrs	r1, r0
34184cd4:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184cd8:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34184cdc:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184ce0:	f7ff bb4e 	b.w	34184380 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
34184ce4:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
34184ce8:	4d28      	ldr	r5, [pc, #160]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184cea:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
34184cec:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34184cf0:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184cf2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184cf6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184cfa:	3e01      	subs	r6, #1
34184cfc:	4301      	orrs	r1, r0
34184cfe:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184d02:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34184d06:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184d0a:	f7ff bb67 	b.w	341843dc <HAL_RCCEx_PeriphCLKConfig+0xe78>
34184d0e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184d12:	4d1e      	ldr	r5, [pc, #120]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184d14:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184d16:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184d1a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184d1c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d20:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d24:	3e01      	subs	r6, #1
34184d26:	4301      	orrs	r1, r0
34184d28:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184d2c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184d30:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184d34:	f7ff b8e3 	b.w	34183efe <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184d38:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184d3c:	4e13      	ldr	r6, [pc, #76]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184d3e:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184d40:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184d44:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184d46:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d4a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d4e:	3f01      	subs	r7, #1
34184d50:	4301      	orrs	r1, r0
34184d52:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184d56:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184d5a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184d5e:	f7fe bfdc 	b.w	34183d1a <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34184d62:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184d66:	4e09      	ldr	r6, [pc, #36]	@ (34184d8c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184d68:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184d6a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184d6e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184d70:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184d74:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184d78:	3f01      	subs	r7, #1
34184d7a:	4305      	orrs	r5, r0
34184d7c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184d80:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184d84:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184d88:	f7fe bf77 	b.w	34183c7a <HAL_RCCEx_PeriphCLKConfig+0x716>
34184d8c:	56028000 	.word	0x56028000
34184d90:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34184d94:	4eda      	ldr	r6, [pc, #872]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184d96:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
34184d9a:	f8d6 1110 	ldr.w	r1, [r6, #272]	@ 0x110
34184d9e:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
34184da2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184da6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184daa:	3f01      	subs	r7, #1
34184dac:	4301      	orrs	r1, r0
34184dae:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184db2:	f8c6 1110 	str.w	r1, [r6, #272]	@ 0x110
34184db6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184dba:	f7fe bfc3 	b.w	34183d44 <HAL_RCCEx_PeriphCLKConfig+0x7e0>
34184dbe:	2780      	movs	r7, #128	@ 0x80
34184dc0:	4dcf      	ldr	r5, [pc, #828]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184dc2:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184dc4:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184dc8:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184dca:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184dce:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184dd2:	3e01      	subs	r6, #1
34184dd4:	4301      	orrs	r1, r0
34184dd6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184dda:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184dde:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184de2:	f7ff b823 	b.w	34183e2c <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34184de6:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184dea:	4dc5      	ldr	r5, [pc, #788]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184dec:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184dee:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184df2:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184df4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184df8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184dfc:	3e01      	subs	r6, #1
34184dfe:	4301      	orrs	r1, r0
34184e00:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184e04:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184e08:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184e0c:	f7ff b9e3 	b.w	341841d6 <HAL_RCCEx_PeriphCLKConfig+0xc72>
34184e10:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184e14:	4dba      	ldr	r5, [pc, #744]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184e16:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184e18:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184e1c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184e1e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e22:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e26:	3e01      	subs	r6, #1
34184e28:	4301      	orrs	r1, r0
34184e2a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184e2e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184e32:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184e36:	f7ff b942 	b.w	341840be <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184e3a:	f44f 7c80 	mov.w	ip, #256	@ 0x100
34184e3e:	4eb0      	ldr	r6, [pc, #704]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184e40:	6ce7      	ldr	r7, [r4, #76]	@ 0x4c
34184e42:	f8d6 10e4 	ldr.w	r1, [r6, #228]	@ 0xe4
34184e46:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184e48:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e4c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e50:	3f01      	subs	r7, #1
34184e52:	4301      	orrs	r1, r0
34184e54:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184e58:	f8c6 10e4 	str.w	r1, [r6, #228]	@ 0xe4
34184e5c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184e60:	f7fe bf2c 	b.w	34183cbc <HAL_RCCEx_PeriphCLKConfig+0x758>
34184e64:	2780      	movs	r7, #128	@ 0x80
34184e66:	4da6      	ldr	r5, [pc, #664]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184e68:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184e6a:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184e6e:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184e70:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e74:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e78:	3e01      	subs	r6, #1
34184e7a:	4301      	orrs	r1, r0
34184e7c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184e80:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184e84:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184e88:	f7fe bff3 	b.w	34183e72 <HAL_RCCEx_PeriphCLKConfig+0x90e>
34184e8c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184e90:	4d9b      	ldr	r5, [pc, #620]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184e92:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184e94:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184e98:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184e9a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e9e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ea2:	3e01      	subs	r6, #1
34184ea4:	4301      	orrs	r1, r0
34184ea6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184eaa:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184eae:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184eb2:	f7ff b8be 	b.w	34184032 <HAL_RCCEx_PeriphCLKConfig+0xace>
34184eb6:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184eba:	4d91      	ldr	r5, [pc, #580]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184ebc:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184ebe:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184ec2:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184ec4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ec8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ecc:	3e01      	subs	r6, #1
34184ece:	4301      	orrs	r1, r0
34184ed0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184ed4:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184ed8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184edc:	f7ff b935 	b.w	3418414a <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34184ee0:	2780      	movs	r7, #128	@ 0x80
34184ee2:	4d87      	ldr	r5, [pc, #540]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184ee4:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184ee6:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184eea:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184eec:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ef0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ef4:	3e01      	subs	r6, #1
34184ef6:	4301      	orrs	r1, r0
34184ef8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184efc:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184f00:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f04:	f7ff b872 	b.w	34183fec <HAL_RCCEx_PeriphCLKConfig+0xa88>
34184f08:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184f0c:	4e7c      	ldr	r6, [pc, #496]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f0e:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184f10:	f8d6 50dc 	ldr.w	r5, [r6, #220]	@ 0xdc
34184f14:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184f16:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184f1a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184f1e:	3f01      	subs	r7, #1
34184f20:	4305      	orrs	r5, r0
34184f22:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184f26:	f8c6 50dc 	str.w	r5, [r6, #220]	@ 0xdc
34184f2a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184f2e:	f7fe bf21 	b.w	34183d74 <HAL_RCCEx_PeriphCLKConfig+0x810>
34184f32:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184f36:	4d72      	ldr	r5, [pc, #456]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f38:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184f3a:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184f3e:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184f40:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f44:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f48:	3e01      	subs	r6, #1
34184f4a:	4301      	orrs	r1, r0
34184f4c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184f50:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184f54:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f58:	f7ff b848 	b.w	34183fec <HAL_RCCEx_PeriphCLKConfig+0xa88>
34184f5c:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184f60:	4d67      	ldr	r5, [pc, #412]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f62:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184f64:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184f68:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184f6a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f6e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f72:	3e01      	subs	r6, #1
34184f74:	4301      	orrs	r1, r0
34184f76:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184f7a:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184f7e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f82:	f7ff b856 	b.w	34184032 <HAL_RCCEx_PeriphCLKConfig+0xace>
34184f86:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184f8a:	4d5d      	ldr	r5, [pc, #372]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f8c:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184f8e:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184f92:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184f94:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f98:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f9c:	3e01      	subs	r6, #1
34184f9e:	4301      	orrs	r1, r0
34184fa0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184fa4:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184fa8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184fac:	f7ff b887 	b.w	341840be <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184fb0:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184fb4:	4d52      	ldr	r5, [pc, #328]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184fb6:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184fb8:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184fbc:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184fbe:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184fc2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184fc6:	3e01      	subs	r6, #1
34184fc8:	4301      	orrs	r1, r0
34184fca:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184fce:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184fd2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184fd6:	f7ff b8b8 	b.w	3418414a <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34184fda:	2780      	movs	r7, #128	@ 0x80
34184fdc:	4d48      	ldr	r5, [pc, #288]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184fde:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184fe0:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184fe4:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184fe6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184fea:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184fee:	3e01      	subs	r6, #1
34184ff0:	4301      	orrs	r1, r0
34184ff2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184ff6:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184ffa:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184ffe:	f7fe bedd 	b.w	34183dbc <HAL_RCCEx_PeriphCLKConfig+0x858>
34185002:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34185006:	4e3e      	ldr	r6, [pc, #248]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34185008:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418500a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418500e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34185010:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185014:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185018:	3f01      	subs	r7, #1
3418501a:	4305      	orrs	r5, r0
3418501c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185020:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34185024:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185028:	f7fe bd09 	b.w	34183a3e <HAL_RCCEx_PeriphCLKConfig+0x4da>
3418502c:	f04f 0c08 	mov.w	ip, #8
34185030:	4e33      	ldr	r6, [pc, #204]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34185032:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34185034:	f8d6 10d0 	ldr.w	r1, [r6, #208]	@ 0xd0
34185038:	6a20      	ldr	r0, [r4, #32]
3418503a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418503e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185042:	3f01      	subs	r7, #1
34185044:	4301      	orrs	r1, r0
34185046:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418504a:	f8c6 10d0 	str.w	r1, [r6, #208]	@ 0xd0
3418504e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185052:	f7fe bb48 	b.w	341836e6 <HAL_RCCEx_PeriphCLKConfig+0x182>
34185056:	f04f 0c80 	mov.w	ip, #128	@ 0x80
3418505a:	4e29      	ldr	r6, [pc, #164]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418505c:	6c67      	ldr	r7, [r4, #68]	@ 0x44
3418505e:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34185062:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34185064:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185068:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418506c:	3f01      	subs	r7, #1
3418506e:	4301      	orrs	r1, r0
34185070:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34185074:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34185078:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418507c:	f7fe bba7 	b.w	341837ce <HAL_RCCEx_PeriphCLKConfig+0x26a>
34185080:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185084:	4d1e      	ldr	r5, [pc, #120]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34185086:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185088:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418508c:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418508e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185092:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185096:	3e01      	subs	r6, #1
34185098:	4301      	orrs	r1, r0
3418509a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418509e:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341850a2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341850a6:	f7ff b8b9 	b.w	3418421c <HAL_RCCEx_PeriphCLKConfig+0xcb8>
341850aa:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341850ae:	4d14      	ldr	r5, [pc, #80]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341850b0:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341850b2:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341850b6:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341850b8:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341850bc:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341850c0:	3e01      	subs	r6, #1
341850c2:	4301      	orrs	r1, r0
341850c4:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341850c8:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341850cc:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341850d0:	f7ff b8c7 	b.w	34184262 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
341850d4:	f04f 0c80 	mov.w	ip, #128	@ 0x80
341850d8:	4e09      	ldr	r6, [pc, #36]	@ (34185100 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341850da:	6c67      	ldr	r7, [r4, #68]	@ 0x44
341850dc:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
341850e0:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341850e2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341850e6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341850ea:	3f01      	subs	r7, #1
341850ec:	4301      	orrs	r1, r0
341850ee:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341850f2:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
341850f6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341850fa:	f7fe bb4b 	b.w	34183794 <HAL_RCCEx_PeriphCLKConfig+0x230>
341850fe:	bf00      	nop
34185100:	56028000 	.word	0x56028000
34185104:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34185108:	4eda      	ldr	r6, [pc, #872]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418510a:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418510c:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34185110:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34185112:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185116:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418511a:	3f01      	subs	r7, #1
3418511c:	4305      	orrs	r5, r0
3418511e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185122:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34185126:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418512a:	f7fe bc46 	b.w	341839ba <HAL_RCCEx_PeriphCLKConfig+0x456>
3418512e:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34185132:	4ed0      	ldr	r6, [pc, #832]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185134:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34185136:	f8d6 50e0 	ldr.w	r5, [r6, #224]	@ 0xe0
3418513a:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418513c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185140:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185144:	3f01      	subs	r7, #1
34185146:	4305      	orrs	r5, r0
34185148:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418514c:	f8c6 50e0 	str.w	r5, [r6, #224]	@ 0xe0
34185150:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185154:	f7fe be0e 	b.w	34183d74 <HAL_RCCEx_PeriphCLKConfig+0x810>
34185158:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418515c:	4dc5      	ldr	r5, [pc, #788]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418515e:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34185160:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34185164:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34185166:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418516a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418516e:	3e01      	subs	r6, #1
34185170:	4301      	orrs	r1, r0
34185172:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185176:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418517a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418517e:	f7fe be78 	b.w	34183e72 <HAL_RCCEx_PeriphCLKConfig+0x90e>
34185182:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185186:	4dbb      	ldr	r5, [pc, #748]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185188:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418518a:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418518e:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185190:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185194:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185198:	3e01      	subs	r6, #1
3418519a:	4301      	orrs	r1, r0
3418519c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341851a0:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341851a4:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341851a8:	f7ff b815 	b.w	341841d6 <HAL_RCCEx_PeriphCLKConfig+0xc72>
341851ac:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341851b0:	4db0      	ldr	r5, [pc, #704]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341851b2:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341851b4:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341851b8:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341851ba:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341851be:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341851c2:	3e01      	subs	r6, #1
341851c4:	4301      	orrs	r1, r0
341851c6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341851ca:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341851ce:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341851d2:	f7fe bf51 	b.w	34184078 <HAL_RCCEx_PeriphCLKConfig+0xb14>
341851d6:	f44f 5c00 	mov.w	ip, #8192	@ 0x2000
341851da:	4ea6      	ldr	r6, [pc, #664]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341851dc:	6f67      	ldr	r7, [r4, #116]	@ 0x74
341851de:	f8d6 10f8 	ldr.w	r1, [r6, #248]	@ 0xf8
341851e2:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341851e4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341851e8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341851ec:	3f01      	subs	r7, #1
341851ee:	4301      	orrs	r1, r0
341851f0:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341851f4:	f8c6 10f8 	str.w	r1, [r6, #248]	@ 0xf8
341851f8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341851fc:	f7fe bd5e 	b.w	34183cbc <HAL_RCCEx_PeriphCLKConfig+0x758>
34185200:	f44f 7780 	mov.w	r7, #256	@ 0x100
34185204:	4d9b      	ldr	r5, [pc, #620]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185206:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34185208:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418520c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418520e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185212:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185216:	3e01      	subs	r6, #1
34185218:	4301      	orrs	r1, r0
3418521a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418521e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34185222:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185226:	f7fe be01 	b.w	34183e2c <HAL_RCCEx_PeriphCLKConfig+0x8c8>
3418522a:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418522e:	4d91      	ldr	r5, [pc, #580]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185230:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185232:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185236:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185238:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418523c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185240:	3e01      	subs	r6, #1
34185242:	4301      	orrs	r1, r0
34185244:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185248:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418524c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185250:	f7ff b82a 	b.w	341842a8 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34185254:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185258:	4d86      	ldr	r5, [pc, #536]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418525a:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418525c:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185260:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185262:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185266:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418526a:	3e01      	subs	r6, #1
3418526c:	4301      	orrs	r1, r0
3418526e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185272:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185276:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418527a:	f7fe be40 	b.w	34183efe <HAL_RCCEx_PeriphCLKConfig+0x99a>
3418527e:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34185282:	4e7c      	ldr	r6, [pc, #496]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185284:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34185286:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418528a:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418528c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185290:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185294:	3f01      	subs	r7, #1
34185296:	4305      	orrs	r5, r0
34185298:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418529c:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341852a0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341852a4:	f7fe bb68 	b.w	34183978 <HAL_RCCEx_PeriphCLKConfig+0x414>
341852a8:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341852ac:	4e71      	ldr	r6, [pc, #452]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341852ae:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341852b0:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341852b4:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341852b6:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341852ba:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341852be:	3f01      	subs	r7, #1
341852c0:	4305      	orrs	r5, r0
341852c2:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341852c6:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341852ca:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341852ce:	f7fe bb95 	b.w	341839fc <HAL_RCCEx_PeriphCLKConfig+0x498>
341852d2:	f04f 0c10 	mov.w	ip, #16
341852d6:	4e67      	ldr	r6, [pc, #412]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341852d8:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
341852da:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
341852de:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
341852e0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341852e4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341852e8:	3f01      	subs	r7, #1
341852ea:	4305      	orrs	r5, r0
341852ec:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341852f0:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
341852f4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341852f8:	f7fe ba0d 	b.w	34183716 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
341852fc:	f04f 0c08 	mov.w	ip, #8
34185300:	4e5c      	ldr	r6, [pc, #368]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185302:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34185304:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34185308:	6a20      	ldr	r0, [r4, #32]
3418530a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418530e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185312:	3f01      	subs	r7, #1
34185314:	4305      	orrs	r5, r0
34185316:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418531a:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
3418531e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185322:	f7fe b9c2 	b.w	341836aa <HAL_RCCEx_PeriphCLKConfig+0x146>
34185326:	f04f 0c08 	mov.w	ip, #8
3418532a:	4e52      	ldr	r6, [pc, #328]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418532c:	6a67      	ldr	r7, [r4, #36]	@ 0x24
3418532e:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34185332:	6a20      	ldr	r0, [r4, #32]
34185334:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185338:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418533c:	3f01      	subs	r7, #1
3418533e:	4305      	orrs	r5, r0
34185340:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185344:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34185348:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418534c:	f7fe b96b 	b.w	34183626 <HAL_RCCEx_PeriphCLKConfig+0xc2>
34185350:	f04f 0c08 	mov.w	ip, #8
34185354:	4e47      	ldr	r6, [pc, #284]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185356:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34185358:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
3418535c:	6a20      	ldr	r0, [r4, #32]
3418535e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185362:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185366:	3f01      	subs	r7, #1
34185368:	4305      	orrs	r5, r0
3418536a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418536e:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34185372:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185376:	f7fe b977 	b.w	34183668 <HAL_RCCEx_PeriphCLKConfig+0x104>
3418537a:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418537e:	4e3d      	ldr	r6, [pc, #244]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185380:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34185382:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34185386:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34185388:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418538c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185390:	3f01      	subs	r7, #1
34185392:	4305      	orrs	r5, r0
34185394:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185398:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418539c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341853a0:	f7fe bb6e 	b.w	34183a80 <HAL_RCCEx_PeriphCLKConfig+0x51c>
341853a4:	f04f 0c80 	mov.w	ip, #128	@ 0x80
341853a8:	4e32      	ldr	r6, [pc, #200]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341853aa:	6c67      	ldr	r7, [r4, #68]	@ 0x44
341853ac:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
341853b0:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341853b2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341853b6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341853ba:	3f01      	subs	r7, #1
341853bc:	4301      	orrs	r1, r0
341853be:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341853c2:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
341853c6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341853ca:	f7fe bca6 	b.w	34183d1a <HAL_RCCEx_PeriphCLKConfig+0x7b6>
341853ce:	2780      	movs	r7, #128	@ 0x80
341853d0:	4d28      	ldr	r5, [pc, #160]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341853d2:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341853d4:	f8d5 30e0 	ldr.w	r3, [r5, #224]	@ 0xe0
341853d8:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341853da:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
341853de:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
341853e2:	3e01      	subs	r6, #1
341853e4:	4303      	orrs	r3, r0
341853e6:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
341853ea:	f8c5 30e0 	str.w	r3, [r5, #224]	@ 0xe0
341853ee:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341853f2:	f7fe bd03 	b.w	34183dfc <HAL_RCCEx_PeriphCLKConfig+0x898>
341853f6:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341853fa:	4d1e      	ldr	r5, [pc, #120]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341853fc:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341853fe:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185402:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185404:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185408:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418540c:	3e01      	subs	r6, #1
3418540e:	4301      	orrs	r1, r0
34185410:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185414:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185418:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418541c:	f7fe be72 	b.w	34184104 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34185420:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185424:	4d13      	ldr	r5, [pc, #76]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185426:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185428:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418542c:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418542e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185432:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185436:	3e01      	subs	r6, #1
34185438:	4301      	orrs	r1, r0
3418543a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418543e:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185442:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185446:	f7fe bea3 	b.w	34184190 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
3418544a:	f04f 0c10 	mov.w	ip, #16
3418544e:	4e09      	ldr	r6, [pc, #36]	@ (34185474 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185450:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34185452:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
34185456:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34185458:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418545c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185460:	3f01      	subs	r7, #1
34185462:	4305      	orrs	r5, r0
34185464:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185468:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
3418546c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185470:	f7fe b972 	b.w	34183758 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34185474:	56028000 	.word	0x56028000
34185478:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418547c:	4e2b      	ldr	r6, [pc, #172]	@ (3418552c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
3418547e:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34185480:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34185484:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34185486:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418548a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418548e:	3f01      	subs	r7, #1
34185490:	4305      	orrs	r5, r0
34185492:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185496:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418549a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418549e:	f7fe bb10 	b.w	34183ac2 <HAL_RCCEx_PeriphCLKConfig+0x55e>
341854a2:	f44f 7780 	mov.w	r7, #256	@ 0x100
341854a6:	4d21      	ldr	r5, [pc, #132]	@ (3418552c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
341854a8:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341854aa:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341854ae:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341854b0:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341854b4:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341854b8:	3e01      	subs	r6, #1
341854ba:	4301      	orrs	r1, r0
341854bc:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341854c0:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341854c4:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341854c8:	f7fe bcf6 	b.w	34183eb8 <HAL_RCCEx_PeriphCLKConfig+0x954>
341854cc:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341854d0:	4d16      	ldr	r5, [pc, #88]	@ (3418552c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
341854d2:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341854d4:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341854d8:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341854da:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341854de:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341854e2:	3e01      	subs	r6, #1
341854e4:	4301      	orrs	r1, r0
341854e6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341854ea:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341854ee:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341854f2:	f7fe bd27 	b.w	34183f44 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
341854f6:	f7fc fd33 	bl	34181f60 <HAL_GetTick>
341854fa:	4605      	mov	r5, r0
341854fc:	4e0b      	ldr	r6, [pc, #44]	@ (3418552c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
341854fe:	6873      	ldr	r3, [r6, #4]
34185500:	0798      	lsls	r0, r3, #30
34185502:	d505      	bpl.n	34185510 <HAL_RCCEx_PeriphCLKConfig+0x1fac>
34185504:	e9d4 3200 	ldrd	r3, r2, [r4]
34185508:	f8d4 0188 	ldr.w	r0, [r4, #392]	@ 0x188
3418550c:	f7fe b840 	b.w	34183590 <HAL_RCCEx_PeriphCLKConfig+0x2c>
34185510:	f7fc fd26 	bl	34181f60 <HAL_GetTick>
34185514:	f241 3388 	movw	r3, #5000	@ 0x1388
34185518:	1b40      	subs	r0, r0, r5
3418551a:	4298      	cmp	r0, r3
3418551c:	d9ef      	bls.n	341854fe <HAL_RCCEx_PeriphCLKConfig+0x1f9a>
3418551e:	f04f 0801 	mov.w	r8, #1
34185522:	e9d4 3200 	ldrd	r3, r2, [r4]
34185526:	f7fe b843 	b.w	341835b0 <HAL_RCCEx_PeriphCLKConfig+0x4c>
3418552a:	bf00      	nop
3418552c:	56028000 	.word	0x56028000

34185530 <HAL_RCCEx_GetPLL1CLKFreq>:
34185530:	4a55      	ldr	r2, [pc, #340]	@ (34185688 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
34185532:	6853      	ldr	r3, [r2, #4]
34185534:	f413 7380 	ands.w	r3, r3, #256	@ 0x100
34185538:	d019      	beq.n	3418556e <HAL_RCCEx_GetPLL1CLKFreq+0x3e>
3418553a:	f8d2 0088 	ldr.w	r0, [r2, #136]	@ 0x88
3418553e:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34185542:	d02d      	beq.n	341855a0 <HAL_RCCEx_GetPLL1CLKFreq+0x70>
34185544:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34185548:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
3418554c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185550:	d02d      	beq.n	341855ae <HAL_RCCEx_GetPLL1CLKFreq+0x7e>
34185552:	d837      	bhi.n	341855c4 <HAL_RCCEx_GetPLL1CLKFreq+0x94>
34185554:	2b00      	cmp	r3, #0
34185556:	f000 8085 	beq.w	34185664 <HAL_RCCEx_GetPLL1CLKFreq+0x134>
3418555a:	6850      	ldr	r0, [r2, #4]
3418555c:	f010 0004 	ands.w	r0, r0, #4
34185560:	d024      	beq.n	341855ac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34185562:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185564:	059a      	lsls	r2, r3, #22
34185566:	f140 808c 	bpl.w	34185682 <HAL_RCCEx_GetPLL1CLKFreq+0x152>
3418556a:	4948      	ldr	r1, [pc, #288]	@ (3418568c <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
3418556c:	e02e      	b.n	341855cc <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
3418556e:	f8d2 0080 	ldr.w	r0, [r2, #128]	@ 0x80
34185572:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34185576:	d012      	beq.n	3418559e <HAL_RCCEx_GetPLL1CLKFreq+0x6e>
34185578:	f8d2 1080 	ldr.w	r1, [r2, #128]	@ 0x80
3418557c:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34185580:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34185584:	d00d      	beq.n	341855a2 <HAL_RCCEx_GetPLL1CLKFreq+0x72>
34185586:	d818      	bhi.n	341855ba <HAL_RCCEx_GetPLL1CLKFreq+0x8a>
34185588:	2900      	cmp	r1, #0
3418558a:	d061      	beq.n	34185650 <HAL_RCCEx_GetPLL1CLKFreq+0x120>
3418558c:	6850      	ldr	r0, [r2, #4]
3418558e:	f010 0004 	ands.w	r0, r0, #4
34185592:	d00b      	beq.n	341855ac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34185594:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185596:	059b      	lsls	r3, r3, #22
34185598:	d471      	bmi.n	3418567e <HAL_RCCEx_GetPLL1CLKFreq+0x14e>
3418559a:	483d      	ldr	r0, [pc, #244]	@ (34185690 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
3418559c:	4770      	bx	lr
3418559e:	4770      	bx	lr
341855a0:	4770      	bx	lr
341855a2:	6850      	ldr	r0, [r2, #4]
341855a4:	f010 0010 	ands.w	r0, r0, #16
341855a8:	d068      	beq.n	3418567c <HAL_RCCEx_GetPLL1CLKFreq+0x14c>
341855aa:	483a      	ldr	r0, [pc, #232]	@ (34185694 <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
341855ac:	4770      	bx	lr
341855ae:	6850      	ldr	r0, [r2, #4]
341855b0:	f010 0010 	ands.w	r0, r0, #16
341855b4:	d0fa      	beq.n	341855ac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
341855b6:	4937      	ldr	r1, [pc, #220]	@ (34185694 <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
341855b8:	e008      	b.n	341855cc <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
341855ba:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341855be:	d15b      	bne.n	34185678 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
341855c0:	4835      	ldr	r0, [pc, #212]	@ (34185698 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
341855c2:	4770      	bx	lr
341855c4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341855c8:	d156      	bne.n	34185678 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
341855ca:	4933      	ldr	r1, [pc, #204]	@ (34185698 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
341855cc:	4b2e      	ldr	r3, [pc, #184]	@ (34185688 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
341855ce:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
341855d2:	f3c2 5c05 	ubfx	ip, r2, #20, #6
341855d6:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
341855da:	4660      	mov	r0, ip
341855dc:	d0e6      	beq.n	341855ac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
341855de:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
341855e2:	f8d3 0084 	ldr.w	r0, [r3, #132]	@ 0x84
341855e6:	f3c2 220b 	ubfx	r2, r2, #8, #12
341855ea:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
341855ee:	ee07 0a10 	vmov	s14, r0
341855f2:	ee07 2a90 	vmov	s15, r2
341855f6:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
341855fa:	eddf 4a28 	vldr	s9, [pc, #160]	@ 3418569c <HAL_RCCEx_GetPLL1CLKFreq+0x16c>
341855fe:	ee07 1a10 	vmov	s14, r1
34185602:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34185606:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
3418560a:	eee5 7a24 	vfma.f32	s15, s10, s9
3418560e:	ee06 ca90 	vmov	s13, ip
34185612:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
34185616:	ee67 7a27 	vmul.f32	s15, s14, s15
3418561a:	f3c2 62c2 	ubfx	r2, r2, #27, #3
3418561e:	ee06 2a10 	vmov	s12, r2
34185622:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34185626:	f8d3 3088 	ldr.w	r3, [r3, #136]	@ 0x88
3418562a:	eef8 5ac6 	vcvt.f32.s32	s11, s12
3418562e:	f3c3 6302 	ubfx	r3, r3, #24, #3
34185632:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34185636:	ee06 3a10 	vmov	s12, r3
3418563a:	ee85 7a25 	vdiv.f32	s14, s10, s11
3418563e:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34185642:	eec7 7a06 	vdiv.f32	s15, s14, s12
34185646:	eefc 7ae7 	vcvt.u32.f32	s15, s15
3418564a:	ee17 0a90 	vmov	r0, s15
3418564e:	4770      	bx	lr
34185650:	6850      	ldr	r0, [r2, #4]
34185652:	f010 0008 	ands.w	r0, r0, #8
34185656:	d0a9      	beq.n	341855ac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34185658:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418565a:	4811      	ldr	r0, [pc, #68]	@ (341856a0 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
3418565c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185660:	40d8      	lsrs	r0, r3
34185662:	4770      	bx	lr
34185664:	6850      	ldr	r0, [r2, #4]
34185666:	f010 0008 	ands.w	r0, r0, #8
3418566a:	d09f      	beq.n	341855ac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
3418566c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418566e:	490c      	ldr	r1, [pc, #48]	@ (341856a0 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34185670:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185674:	40d9      	lsrs	r1, r3
34185676:	e7a9      	b.n	341855cc <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34185678:	2000      	movs	r0, #0
3418567a:	4770      	bx	lr
3418567c:	4770      	bx	lr
3418567e:	4803      	ldr	r0, [pc, #12]	@ (3418568c <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
34185680:	4770      	bx	lr
34185682:	4903      	ldr	r1, [pc, #12]	@ (34185690 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
34185684:	e7a2      	b.n	341855cc <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34185686:	bf00      	nop
34185688:	56028000 	.word	0x56028000
3418568c:	00f42400 	.word	0x00f42400
34185690:	003d0900 	.word	0x003d0900
34185694:	02dc6c00 	.word	0x02dc6c00
34185698:	00bb8000 	.word	0x00bb8000
3418569c:	33800000 	.word	0x33800000
341856a0:	03d09000 	.word	0x03d09000

341856a4 <HAL_RCCEx_GetPLL2CLKFreq>:
341856a4:	4a55      	ldr	r2, [pc, #340]	@ (341857fc <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
341856a6:	6853      	ldr	r3, [r2, #4]
341856a8:	f413 7300 	ands.w	r3, r3, #512	@ 0x200
341856ac:	d019      	beq.n	341856e2 <HAL_RCCEx_GetPLL2CLKFreq+0x3e>
341856ae:	f8d2 0098 	ldr.w	r0, [r2, #152]	@ 0x98
341856b2:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
341856b6:	d02d      	beq.n	34185714 <HAL_RCCEx_GetPLL2CLKFreq+0x70>
341856b8:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
341856bc:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
341856c0:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341856c4:	d02d      	beq.n	34185722 <HAL_RCCEx_GetPLL2CLKFreq+0x7e>
341856c6:	d837      	bhi.n	34185738 <HAL_RCCEx_GetPLL2CLKFreq+0x94>
341856c8:	2b00      	cmp	r3, #0
341856ca:	f000 8085 	beq.w	341857d8 <HAL_RCCEx_GetPLL2CLKFreq+0x134>
341856ce:	6850      	ldr	r0, [r2, #4]
341856d0:	f010 0004 	ands.w	r0, r0, #4
341856d4:	d024      	beq.n	34185720 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
341856d6:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341856d8:	059a      	lsls	r2, r3, #22
341856da:	f140 808c 	bpl.w	341857f6 <HAL_RCCEx_GetPLL2CLKFreq+0x152>
341856de:	4948      	ldr	r1, [pc, #288]	@ (34185800 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
341856e0:	e02e      	b.n	34185740 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
341856e2:	f8d2 0090 	ldr.w	r0, [r2, #144]	@ 0x90
341856e6:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
341856ea:	d012      	beq.n	34185712 <HAL_RCCEx_GetPLL2CLKFreq+0x6e>
341856ec:	f8d2 1090 	ldr.w	r1, [r2, #144]	@ 0x90
341856f0:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
341856f4:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341856f8:	d00d      	beq.n	34185716 <HAL_RCCEx_GetPLL2CLKFreq+0x72>
341856fa:	d818      	bhi.n	3418572e <HAL_RCCEx_GetPLL2CLKFreq+0x8a>
341856fc:	2900      	cmp	r1, #0
341856fe:	d061      	beq.n	341857c4 <HAL_RCCEx_GetPLL2CLKFreq+0x120>
34185700:	6850      	ldr	r0, [r2, #4]
34185702:	f010 0004 	ands.w	r0, r0, #4
34185706:	d00b      	beq.n	34185720 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34185708:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418570a:	059b      	lsls	r3, r3, #22
3418570c:	d471      	bmi.n	341857f2 <HAL_RCCEx_GetPLL2CLKFreq+0x14e>
3418570e:	483d      	ldr	r0, [pc, #244]	@ (34185804 <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34185710:	4770      	bx	lr
34185712:	4770      	bx	lr
34185714:	4770      	bx	lr
34185716:	6850      	ldr	r0, [r2, #4]
34185718:	f010 0010 	ands.w	r0, r0, #16
3418571c:	d068      	beq.n	341857f0 <HAL_RCCEx_GetPLL2CLKFreq+0x14c>
3418571e:	483a      	ldr	r0, [pc, #232]	@ (34185808 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34185720:	4770      	bx	lr
34185722:	6850      	ldr	r0, [r2, #4]
34185724:	f010 0010 	ands.w	r0, r0, #16
34185728:	d0fa      	beq.n	34185720 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
3418572a:	4937      	ldr	r1, [pc, #220]	@ (34185808 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
3418572c:	e008      	b.n	34185740 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
3418572e:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34185732:	d15b      	bne.n	341857ec <HAL_RCCEx_GetPLL2CLKFreq+0x148>
34185734:	4835      	ldr	r0, [pc, #212]	@ (3418580c <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34185736:	4770      	bx	lr
34185738:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418573c:	d156      	bne.n	341857ec <HAL_RCCEx_GetPLL2CLKFreq+0x148>
3418573e:	4933      	ldr	r1, [pc, #204]	@ (3418580c <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34185740:	4b2e      	ldr	r3, [pc, #184]	@ (341857fc <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
34185742:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34185746:	f3c2 5c05 	ubfx	ip, r2, #20, #6
3418574a:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
3418574e:	4660      	mov	r0, ip
34185750:	d0e6      	beq.n	34185720 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34185752:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34185756:	f8d3 0094 	ldr.w	r0, [r3, #148]	@ 0x94
3418575a:	f3c2 220b 	ubfx	r2, r2, #8, #12
3418575e:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34185762:	ee07 0a10 	vmov	s14, r0
34185766:	ee07 2a90 	vmov	s15, r2
3418576a:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
3418576e:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185810 <HAL_RCCEx_GetPLL2CLKFreq+0x16c>
34185772:	ee07 1a10 	vmov	s14, r1
34185776:	eef8 7ae7 	vcvt.f32.s32	s15, s15
3418577a:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
3418577e:	eee5 7a24 	vfma.f32	s15, s10, s9
34185782:	ee06 ca90 	vmov	s13, ip
34185786:	f8d3 2098 	ldr.w	r2, [r3, #152]	@ 0x98
3418578a:	ee67 7a27 	vmul.f32	s15, s14, s15
3418578e:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34185792:	ee06 2a10 	vmov	s12, r2
34185796:	eef8 6ae6 	vcvt.f32.s32	s13, s13
3418579a:	f8d3 3098 	ldr.w	r3, [r3, #152]	@ 0x98
3418579e:	eef8 5ac6 	vcvt.f32.s32	s11, s12
341857a2:	f3c3 6302 	ubfx	r3, r3, #24, #3
341857a6:	ee87 5aa6 	vdiv.f32	s10, s15, s13
341857aa:	ee06 3a10 	vmov	s12, r3
341857ae:	ee85 7a25 	vdiv.f32	s14, s10, s11
341857b2:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
341857b6:	eec7 7a06 	vdiv.f32	s15, s14, s12
341857ba:	eefc 7ae7 	vcvt.u32.f32	s15, s15
341857be:	ee17 0a90 	vmov	r0, s15
341857c2:	4770      	bx	lr
341857c4:	6850      	ldr	r0, [r2, #4]
341857c6:	f010 0008 	ands.w	r0, r0, #8
341857ca:	d0a9      	beq.n	34185720 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
341857cc:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341857ce:	4811      	ldr	r0, [pc, #68]	@ (34185814 <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
341857d0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341857d4:	40d8      	lsrs	r0, r3
341857d6:	4770      	bx	lr
341857d8:	6850      	ldr	r0, [r2, #4]
341857da:	f010 0008 	ands.w	r0, r0, #8
341857de:	d09f      	beq.n	34185720 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
341857e0:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341857e2:	490c      	ldr	r1, [pc, #48]	@ (34185814 <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
341857e4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341857e8:	40d9      	lsrs	r1, r3
341857ea:	e7a9      	b.n	34185740 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
341857ec:	2000      	movs	r0, #0
341857ee:	4770      	bx	lr
341857f0:	4770      	bx	lr
341857f2:	4803      	ldr	r0, [pc, #12]	@ (34185800 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
341857f4:	4770      	bx	lr
341857f6:	4903      	ldr	r1, [pc, #12]	@ (34185804 <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
341857f8:	e7a2      	b.n	34185740 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
341857fa:	bf00      	nop
341857fc:	56028000 	.word	0x56028000
34185800:	00f42400 	.word	0x00f42400
34185804:	003d0900 	.word	0x003d0900
34185808:	02dc6c00 	.word	0x02dc6c00
3418580c:	00bb8000 	.word	0x00bb8000
34185810:	33800000 	.word	0x33800000
34185814:	03d09000 	.word	0x03d09000

34185818 <HAL_RCCEx_GetPLL3CLKFreq>:
34185818:	4a55      	ldr	r2, [pc, #340]	@ (34185970 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
3418581a:	6853      	ldr	r3, [r2, #4]
3418581c:	f413 6380 	ands.w	r3, r3, #1024	@ 0x400
34185820:	d019      	beq.n	34185856 <HAL_RCCEx_GetPLL3CLKFreq+0x3e>
34185822:	f8d2 00a8 	ldr.w	r0, [r2, #168]	@ 0xa8
34185826:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
3418582a:	d02d      	beq.n	34185888 <HAL_RCCEx_GetPLL3CLKFreq+0x70>
3418582c:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34185830:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185834:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185838:	d02d      	beq.n	34185896 <HAL_RCCEx_GetPLL3CLKFreq+0x7e>
3418583a:	d837      	bhi.n	341858ac <HAL_RCCEx_GetPLL3CLKFreq+0x94>
3418583c:	2b00      	cmp	r3, #0
3418583e:	f000 8085 	beq.w	3418594c <HAL_RCCEx_GetPLL3CLKFreq+0x134>
34185842:	6850      	ldr	r0, [r2, #4]
34185844:	f010 0004 	ands.w	r0, r0, #4
34185848:	d024      	beq.n	34185894 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418584a:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418584c:	059a      	lsls	r2, r3, #22
3418584e:	f140 808c 	bpl.w	3418596a <HAL_RCCEx_GetPLL3CLKFreq+0x152>
34185852:	4948      	ldr	r1, [pc, #288]	@ (34185974 <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
34185854:	e02e      	b.n	341858b4 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185856:	f8d2 00a0 	ldr.w	r0, [r2, #160]	@ 0xa0
3418585a:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
3418585e:	d012      	beq.n	34185886 <HAL_RCCEx_GetPLL3CLKFreq+0x6e>
34185860:	f8d2 10a0 	ldr.w	r1, [r2, #160]	@ 0xa0
34185864:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34185868:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
3418586c:	d00d      	beq.n	3418588a <HAL_RCCEx_GetPLL3CLKFreq+0x72>
3418586e:	d818      	bhi.n	341858a2 <HAL_RCCEx_GetPLL3CLKFreq+0x8a>
34185870:	2900      	cmp	r1, #0
34185872:	d061      	beq.n	34185938 <HAL_RCCEx_GetPLL3CLKFreq+0x120>
34185874:	6850      	ldr	r0, [r2, #4]
34185876:	f010 0004 	ands.w	r0, r0, #4
3418587a:	d00b      	beq.n	34185894 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418587c:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418587e:	059b      	lsls	r3, r3, #22
34185880:	d471      	bmi.n	34185966 <HAL_RCCEx_GetPLL3CLKFreq+0x14e>
34185882:	483d      	ldr	r0, [pc, #244]	@ (34185978 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
34185884:	4770      	bx	lr
34185886:	4770      	bx	lr
34185888:	4770      	bx	lr
3418588a:	6850      	ldr	r0, [r2, #4]
3418588c:	f010 0010 	ands.w	r0, r0, #16
34185890:	d068      	beq.n	34185964 <HAL_RCCEx_GetPLL3CLKFreq+0x14c>
34185892:	483a      	ldr	r0, [pc, #232]	@ (3418597c <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
34185894:	4770      	bx	lr
34185896:	6850      	ldr	r0, [r2, #4]
34185898:	f010 0010 	ands.w	r0, r0, #16
3418589c:	d0fa      	beq.n	34185894 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418589e:	4937      	ldr	r1, [pc, #220]	@ (3418597c <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
341858a0:	e008      	b.n	341858b4 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
341858a2:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341858a6:	d15b      	bne.n	34185960 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
341858a8:	4835      	ldr	r0, [pc, #212]	@ (34185980 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
341858aa:	4770      	bx	lr
341858ac:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341858b0:	d156      	bne.n	34185960 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
341858b2:	4933      	ldr	r1, [pc, #204]	@ (34185980 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
341858b4:	4b2e      	ldr	r3, [pc, #184]	@ (34185970 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
341858b6:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
341858ba:	f3c2 5c05 	ubfx	ip, r2, #20, #6
341858be:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
341858c2:	4660      	mov	r0, ip
341858c4:	d0e6      	beq.n	34185894 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
341858c6:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
341858ca:	f8d3 00a4 	ldr.w	r0, [r3, #164]	@ 0xa4
341858ce:	f3c2 220b 	ubfx	r2, r2, #8, #12
341858d2:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
341858d6:	ee07 0a10 	vmov	s14, r0
341858da:	ee07 2a90 	vmov	s15, r2
341858de:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
341858e2:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185984 <HAL_RCCEx_GetPLL3CLKFreq+0x16c>
341858e6:	ee07 1a10 	vmov	s14, r1
341858ea:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341858ee:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341858f2:	eee5 7a24 	vfma.f32	s15, s10, s9
341858f6:	ee06 ca90 	vmov	s13, ip
341858fa:	f8d3 20a8 	ldr.w	r2, [r3, #168]	@ 0xa8
341858fe:	ee67 7a27 	vmul.f32	s15, s14, s15
34185902:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34185906:	ee06 2a10 	vmov	s12, r2
3418590a:	eef8 6ae6 	vcvt.f32.s32	s13, s13
3418590e:	f8d3 30a8 	ldr.w	r3, [r3, #168]	@ 0xa8
34185912:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34185916:	f3c3 6302 	ubfx	r3, r3, #24, #3
3418591a:	ee87 5aa6 	vdiv.f32	s10, s15, s13
3418591e:	ee06 3a10 	vmov	s12, r3
34185922:	ee85 7a25 	vdiv.f32	s14, s10, s11
34185926:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
3418592a:	eec7 7a06 	vdiv.f32	s15, s14, s12
3418592e:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185932:	ee17 0a90 	vmov	r0, s15
34185936:	4770      	bx	lr
34185938:	6850      	ldr	r0, [r2, #4]
3418593a:	f010 0008 	ands.w	r0, r0, #8
3418593e:	d0a9      	beq.n	34185894 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185940:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185942:	4811      	ldr	r0, [pc, #68]	@ (34185988 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34185944:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185948:	40d8      	lsrs	r0, r3
3418594a:	4770      	bx	lr
3418594c:	6850      	ldr	r0, [r2, #4]
3418594e:	f010 0008 	ands.w	r0, r0, #8
34185952:	d09f      	beq.n	34185894 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185954:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185956:	490c      	ldr	r1, [pc, #48]	@ (34185988 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34185958:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418595c:	40d9      	lsrs	r1, r3
3418595e:	e7a9      	b.n	341858b4 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185960:	2000      	movs	r0, #0
34185962:	4770      	bx	lr
34185964:	4770      	bx	lr
34185966:	4803      	ldr	r0, [pc, #12]	@ (34185974 <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
34185968:	4770      	bx	lr
3418596a:	4903      	ldr	r1, [pc, #12]	@ (34185978 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
3418596c:	e7a2      	b.n	341858b4 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
3418596e:	bf00      	nop
34185970:	56028000 	.word	0x56028000
34185974:	00f42400 	.word	0x00f42400
34185978:	003d0900 	.word	0x003d0900
3418597c:	02dc6c00 	.word	0x02dc6c00
34185980:	00bb8000 	.word	0x00bb8000
34185984:	33800000 	.word	0x33800000
34185988:	03d09000 	.word	0x03d09000

3418598c <HAL_RCCEx_GetPLL4CLKFreq>:
3418598c:	4a55      	ldr	r2, [pc, #340]	@ (34185ae4 <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
3418598e:	6853      	ldr	r3, [r2, #4]
34185990:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34185994:	d019      	beq.n	341859ca <HAL_RCCEx_GetPLL4CLKFreq+0x3e>
34185996:	f8d2 00b8 	ldr.w	r0, [r2, #184]	@ 0xb8
3418599a:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
3418599e:	d02d      	beq.n	341859fc <HAL_RCCEx_GetPLL4CLKFreq+0x70>
341859a0:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
341859a4:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
341859a8:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341859ac:	d02d      	beq.n	34185a0a <HAL_RCCEx_GetPLL4CLKFreq+0x7e>
341859ae:	d837      	bhi.n	34185a20 <HAL_RCCEx_GetPLL4CLKFreq+0x94>
341859b0:	2b00      	cmp	r3, #0
341859b2:	f000 8085 	beq.w	34185ac0 <HAL_RCCEx_GetPLL4CLKFreq+0x134>
341859b6:	6850      	ldr	r0, [r2, #4]
341859b8:	f010 0004 	ands.w	r0, r0, #4
341859bc:	d024      	beq.n	34185a08 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341859be:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341859c0:	059a      	lsls	r2, r3, #22
341859c2:	f140 808c 	bpl.w	34185ade <HAL_RCCEx_GetPLL4CLKFreq+0x152>
341859c6:	4948      	ldr	r1, [pc, #288]	@ (34185ae8 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
341859c8:	e02e      	b.n	34185a28 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341859ca:	f8d2 00b0 	ldr.w	r0, [r2, #176]	@ 0xb0
341859ce:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
341859d2:	d012      	beq.n	341859fa <HAL_RCCEx_GetPLL4CLKFreq+0x6e>
341859d4:	f8d2 10b0 	ldr.w	r1, [r2, #176]	@ 0xb0
341859d8:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
341859dc:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341859e0:	d00d      	beq.n	341859fe <HAL_RCCEx_GetPLL4CLKFreq+0x72>
341859e2:	d818      	bhi.n	34185a16 <HAL_RCCEx_GetPLL4CLKFreq+0x8a>
341859e4:	2900      	cmp	r1, #0
341859e6:	d061      	beq.n	34185aac <HAL_RCCEx_GetPLL4CLKFreq+0x120>
341859e8:	6850      	ldr	r0, [r2, #4]
341859ea:	f010 0004 	ands.w	r0, r0, #4
341859ee:	d00b      	beq.n	34185a08 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341859f0:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341859f2:	059b      	lsls	r3, r3, #22
341859f4:	d471      	bmi.n	34185ada <HAL_RCCEx_GetPLL4CLKFreq+0x14e>
341859f6:	483d      	ldr	r0, [pc, #244]	@ (34185aec <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
341859f8:	4770      	bx	lr
341859fa:	4770      	bx	lr
341859fc:	4770      	bx	lr
341859fe:	6850      	ldr	r0, [r2, #4]
34185a00:	f010 0010 	ands.w	r0, r0, #16
34185a04:	d068      	beq.n	34185ad8 <HAL_RCCEx_GetPLL4CLKFreq+0x14c>
34185a06:	483a      	ldr	r0, [pc, #232]	@ (34185af0 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
34185a08:	4770      	bx	lr
34185a0a:	6850      	ldr	r0, [r2, #4]
34185a0c:	f010 0010 	ands.w	r0, r0, #16
34185a10:	d0fa      	beq.n	34185a08 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185a12:	4937      	ldr	r1, [pc, #220]	@ (34185af0 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
34185a14:	e008      	b.n	34185a28 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185a16:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34185a1a:	d15b      	bne.n	34185ad4 <HAL_RCCEx_GetPLL4CLKFreq+0x148>
34185a1c:	4835      	ldr	r0, [pc, #212]	@ (34185af4 <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
34185a1e:	4770      	bx	lr
34185a20:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185a24:	d156      	bne.n	34185ad4 <HAL_RCCEx_GetPLL4CLKFreq+0x148>
34185a26:	4933      	ldr	r1, [pc, #204]	@ (34185af4 <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
34185a28:	4b2e      	ldr	r3, [pc, #184]	@ (34185ae4 <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
34185a2a:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34185a2e:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34185a32:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34185a36:	4660      	mov	r0, ip
34185a38:	d0e6      	beq.n	34185a08 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185a3a:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34185a3e:	f8d3 00b4 	ldr.w	r0, [r3, #180]	@ 0xb4
34185a42:	f3c2 220b 	ubfx	r2, r2, #8, #12
34185a46:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34185a4a:	ee07 0a10 	vmov	s14, r0
34185a4e:	ee07 2a90 	vmov	s15, r2
34185a52:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34185a56:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185af8 <HAL_RCCEx_GetPLL4CLKFreq+0x16c>
34185a5a:	ee07 1a10 	vmov	s14, r1
34185a5e:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34185a62:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34185a66:	eee5 7a24 	vfma.f32	s15, s10, s9
34185a6a:	ee06 ca90 	vmov	s13, ip
34185a6e:	f8d3 20b8 	ldr.w	r2, [r3, #184]	@ 0xb8
34185a72:	ee67 7a27 	vmul.f32	s15, s14, s15
34185a76:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34185a7a:	ee06 2a10 	vmov	s12, r2
34185a7e:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34185a82:	f8d3 30b8 	ldr.w	r3, [r3, #184]	@ 0xb8
34185a86:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34185a8a:	f3c3 6302 	ubfx	r3, r3, #24, #3
34185a8e:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34185a92:	ee06 3a10 	vmov	s12, r3
34185a96:	ee85 7a25 	vdiv.f32	s14, s10, s11
34185a9a:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34185a9e:	eec7 7a06 	vdiv.f32	s15, s14, s12
34185aa2:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185aa6:	ee17 0a90 	vmov	r0, s15
34185aaa:	4770      	bx	lr
34185aac:	6850      	ldr	r0, [r2, #4]
34185aae:	f010 0008 	ands.w	r0, r0, #8
34185ab2:	d0a9      	beq.n	34185a08 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185ab4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185ab6:	4811      	ldr	r0, [pc, #68]	@ (34185afc <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
34185ab8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185abc:	40d8      	lsrs	r0, r3
34185abe:	4770      	bx	lr
34185ac0:	6850      	ldr	r0, [r2, #4]
34185ac2:	f010 0008 	ands.w	r0, r0, #8
34185ac6:	d09f      	beq.n	34185a08 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185ac8:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185aca:	490c      	ldr	r1, [pc, #48]	@ (34185afc <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
34185acc:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185ad0:	40d9      	lsrs	r1, r3
34185ad2:	e7a9      	b.n	34185a28 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185ad4:	2000      	movs	r0, #0
34185ad6:	4770      	bx	lr
34185ad8:	4770      	bx	lr
34185ada:	4803      	ldr	r0, [pc, #12]	@ (34185ae8 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
34185adc:	4770      	bx	lr
34185ade:	4903      	ldr	r1, [pc, #12]	@ (34185aec <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
34185ae0:	e7a2      	b.n	34185a28 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185ae2:	bf00      	nop
34185ae4:	56028000 	.word	0x56028000
34185ae8:	00f42400 	.word	0x00f42400
34185aec:	003d0900 	.word	0x003d0900
34185af0:	02dc6c00 	.word	0x02dc6c00
34185af4:	00bb8000 	.word	0x00bb8000
34185af8:	33800000 	.word	0x33800000
34185afc:	03d09000 	.word	0x03d09000

34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>:
34185b00:	4b43      	ldr	r3, [pc, #268]	@ (34185c10 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b02:	f8d3 0248 	ldr.w	r0, [r3, #584]	@ 0x248
34185b06:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185b0a:	d00d      	beq.n	34185b28 <RCCEx_GetCLKPCLKFreq.constprop.0+0x28>
34185b0c:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
34185b10:	b510      	push	{r4, lr}
34185b12:	f003 0307 	and.w	r3, r3, #7
34185b16:	3b01      	subs	r3, #1
34185b18:	2b06      	cmp	r3, #6
34185b1a:	d86c      	bhi.n	34185bf6 <RCCEx_GetCLKPCLKFreq.constprop.0+0xf6>
34185b1c:	e8df f003 	tbb	[pc, r3]
34185b20:	291e1710 	.word	0x291e1710
34185b24:	3f34      	.short	0x3f34
34185b26:	05          	.byte	0x05
34185b27:	00          	.byte	0x00
34185b28:	4770      	bx	lr
34185b2a:	4b39      	ldr	r3, [pc, #228]	@ (34185c10 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b2c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185b30:	f410 2000 	ands.w	r0, r0, #524288	@ 0x80000
34185b34:	d00a      	beq.n	34185b4c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185b36:	f8d3 0110 	ldr.w	r0, [r3, #272]	@ 0x110
34185b3a:	f8d3 3110 	ldr.w	r3, [r3, #272]	@ 0x110
34185b3e:	e038      	b.n	34185bb2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185b40:	4b33      	ldr	r3, [pc, #204]	@ (34185c10 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b42:	6858      	ldr	r0, [r3, #4]
34185b44:	f010 0004 	ands.w	r0, r0, #4
34185b48:	d000      	beq.n	34185b4c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185b4a:	4832      	ldr	r0, [pc, #200]	@ (34185c14 <RCCEx_GetCLKPCLKFreq.constprop.0+0x114>)
34185b4c:	bd10      	pop	{r4, pc}
34185b4e:	4b30      	ldr	r3, [pc, #192]	@ (34185c10 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b50:	6858      	ldr	r0, [r3, #4]
34185b52:	f010 0010 	ands.w	r0, r0, #16
34185b56:	d0f9      	beq.n	34185b4c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185b58:	482f      	ldr	r0, [pc, #188]	@ (34185c18 <RCCEx_GetCLKPCLKFreq.constprop.0+0x118>)
34185b5a:	bd10      	pop	{r4, pc}
34185b5c:	4b2c      	ldr	r3, [pc, #176]	@ (34185c10 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b5e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185b62:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
34185b66:	d0f1      	beq.n	34185b4c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185b68:	f8d3 010c 	ldr.w	r0, [r3, #268]	@ 0x10c
34185b6c:	f8d3 310c 	ldr.w	r3, [r3, #268]	@ 0x10c
34185b70:	e01f      	b.n	34185bb2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185b72:	4b27      	ldr	r3, [pc, #156]	@ (34185c10 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b74:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185b78:	f010 0010 	ands.w	r0, r0, #16
34185b7c:	d0e6      	beq.n	34185b4c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185b7e:	f8d3 00d4 	ldr.w	r0, [r3, #212]	@ 0xd4
34185b82:	f8d3 30d4 	ldr.w	r3, [r3, #212]	@ 0xd4
34185b86:	e014      	b.n	34185bb2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185b88:	4b21      	ldr	r3, [pc, #132]	@ (34185c10 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b8a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185b8e:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34185b92:	d0db      	beq.n	34185b4c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185b94:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34185b98:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
34185b9c:	e009      	b.n	34185bb2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185b9e:	4b1c      	ldr	r3, [pc, #112]	@ (34185c10 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185ba0:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185ba4:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185ba8:	d0d0      	beq.n	34185b4c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185baa:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185bae:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185bb2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185bb6:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185bba:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185bbe:	f100 0401 	add.w	r4, r0, #1
34185bc2:	d00e      	beq.n	34185be2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xe2>
34185bc4:	d805      	bhi.n	34185bd2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xd2>
34185bc6:	b18b      	cbz	r3, 34185bec <RCCEx_GetCLKPCLKFreq.constprop.0+0xec>
34185bc8:	f7ff fd6c 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34185bcc:	fbb0 f0f4 	udiv	r0, r0, r4
34185bd0:	bd10      	pop	{r4, pc}
34185bd2:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185bd6:	d113      	bne.n	34185c00 <RCCEx_GetCLKPCLKFreq.constprop.0+0x100>
34185bd8:	f7ff fed8 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34185bdc:	fbb0 f0f4 	udiv	r0, r0, r4
34185be0:	bd10      	pop	{r4, pc}
34185be2:	f7ff fe19 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34185be6:	fbb0 f0f4 	udiv	r0, r0, r4
34185bea:	bd10      	pop	{r4, pc}
34185bec:	f7ff fca0 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34185bf0:	fbb0 f0f4 	udiv	r0, r0, r4
34185bf4:	bd10      	pop	{r4, pc}
34185bf6:	4a06      	ldr	r2, [pc, #24]	@ (34185c10 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185bf8:	6853      	ldr	r3, [r2, #4]
34185bfa:	f013 0308 	ands.w	r3, r3, #8
34185bfe:	d101      	bne.n	34185c04 <RCCEx_GetCLKPCLKFreq.constprop.0+0x104>
34185c00:	2000      	movs	r0, #0
34185c02:	bd10      	pop	{r4, pc}
34185c04:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185c06:	4805      	ldr	r0, [pc, #20]	@ (34185c1c <RCCEx_GetCLKPCLKFreq.constprop.0+0x11c>)
34185c08:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185c0c:	40d8      	lsrs	r0, r3
34185c0e:	bd10      	pop	{r4, pc}
34185c10:	56028000 	.word	0x56028000
34185c14:	003d0900 	.word	0x003d0900
34185c18:	02dc6c00 	.word	0x02dc6c00
34185c1c:	03d09000 	.word	0x03d09000

34185c20 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>:
34185c20:	4b35      	ldr	r3, [pc, #212]	@ (34185cf8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185c22:	b510      	push	{r4, lr}
34185c24:	f8d3 3164 	ldr.w	r3, [r3, #356]	@ 0x164
34185c28:	f003 0307 	and.w	r3, r3, #7
34185c2c:	2b06      	cmp	r3, #6
34185c2e:	d860      	bhi.n	34185cf2 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
34185c30:	e8df f003 	tbb	[pc, r3]
34185c34:	30161206 	.word	0x30161206
34185c38:	423b      	.short	0x423b
34185c3a:	04          	.byte	0x04
34185c3b:	00          	.byte	0x00
34185c3c:	482f      	ldr	r0, [pc, #188]	@ (34185cfc <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xdc>)
34185c3e:	bd10      	pop	{r4, pc}
34185c40:	f7fd fbf2 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34185c44:	4b2c      	ldr	r3, [pc, #176]	@ (34185cf8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185c46:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185c48:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185c4a:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185c4e:	f003 0307 	and.w	r3, r3, #7
34185c52:	40d0      	lsrs	r0, r2
34185c54:	40d8      	lsrs	r0, r3
34185c56:	bd10      	pop	{r4, pc}
34185c58:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185c5c:	f7ff bf50 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185c60:	4b25      	ldr	r3, [pc, #148]	@ (34185cf8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185c62:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185c66:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185c6a:	d0e8      	beq.n	34185c3e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185c6c:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34185c70:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
34185c74:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185c78:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185c7c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185c80:	f100 0401 	add.w	r4, r0, #1
34185c84:	d030      	beq.n	34185ce8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xc8>
34185c86:	d827      	bhi.n	34185cd8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xb8>
34185c88:	b30b      	cbz	r3, 34185cce <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xae>
34185c8a:	f7ff fd0b 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34185c8e:	fbb0 f0f4 	udiv	r0, r0, r4
34185c92:	bd10      	pop	{r4, pc}
34185c94:	4b18      	ldr	r3, [pc, #96]	@ (34185cf8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185c96:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185c9a:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185c9e:	d0ce      	beq.n	34185c3e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185ca0:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185ca4:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185ca8:	e7e4      	b.n	34185c74 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x54>
34185caa:	4b13      	ldr	r3, [pc, #76]	@ (34185cf8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185cac:	6858      	ldr	r0, [r3, #4]
34185cae:	f010 0004 	ands.w	r0, r0, #4
34185cb2:	d0c4      	beq.n	34185c3e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185cb4:	4812      	ldr	r0, [pc, #72]	@ (34185d00 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe0>)
34185cb6:	bd10      	pop	{r4, pc}
34185cb8:	4b0f      	ldr	r3, [pc, #60]	@ (34185cf8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185cba:	6858      	ldr	r0, [r3, #4]
34185cbc:	f010 0008 	ands.w	r0, r0, #8
34185cc0:	d0bd      	beq.n	34185c3e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185cc2:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185cc4:	480f      	ldr	r0, [pc, #60]	@ (34185d04 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe4>)
34185cc6:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185cca:	40d8      	lsrs	r0, r3
34185ccc:	bd10      	pop	{r4, pc}
34185cce:	f7ff fc2f 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34185cd2:	fbb0 f0f4 	udiv	r0, r0, r4
34185cd6:	bd10      	pop	{r4, pc}
34185cd8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185cdc:	d109      	bne.n	34185cf2 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
34185cde:	f7ff fe55 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34185ce2:	fbb0 f0f4 	udiv	r0, r0, r4
34185ce6:	bd10      	pop	{r4, pc}
34185ce8:	f7ff fd96 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34185cec:	fbb0 f0f4 	udiv	r0, r0, r4
34185cf0:	bd10      	pop	{r4, pc}
34185cf2:	2000      	movs	r0, #0
34185cf4:	bd10      	pop	{r4, pc}
34185cf6:	bf00      	nop
34185cf8:	56028000 	.word	0x56028000
34185cfc:	00bb8000 	.word	0x00bb8000
34185d00:	003d0900 	.word	0x003d0900
34185d04:	03d09000 	.word	0x03d09000

34185d08 <RCCEx_GetXSPICLKFreq>:
34185d08:	2303      	movs	r3, #3
34185d0a:	4a3e      	ldr	r2, [pc, #248]	@ (34185e04 <RCCEx_GetXSPICLKFreq+0xfc>)
34185d0c:	b510      	push	{r4, lr}
34185d0e:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
34185d12:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185d16:	4093      	lsls	r3, r2
34185d18:	4023      	ands	r3, r4
34185d1a:	493b      	ldr	r1, [pc, #236]	@ (34185e08 <RCCEx_GetXSPICLKFreq+0x100>)
34185d1c:	40d3      	lsrs	r3, r2
34185d1e:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185d22:	4288      	cmp	r0, r1
34185d24:	d02b      	beq.n	34185d7e <RCCEx_GetXSPICLKFreq+0x76>
34185d26:	d815      	bhi.n	34185d54 <RCCEx_GetXSPICLKFreq+0x4c>
34185d28:	4b38      	ldr	r3, [pc, #224]	@ (34185e0c <RCCEx_GetXSPICLKFreq+0x104>)
34185d2a:	4298      	cmp	r0, r3
34185d2c:	d039      	beq.n	34185da2 <RCCEx_GetXSPICLKFreq+0x9a>
34185d2e:	d831      	bhi.n	34185d94 <RCCEx_GetXSPICLKFreq+0x8c>
34185d30:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185d34:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185d38:	429a      	cmp	r2, r3
34185d3a:	d003      	beq.n	34185d44 <RCCEx_GetXSPICLKFreq+0x3c>
34185d3c:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185d40:	4298      	cmp	r0, r3
34185d42:	d112      	bne.n	34185d6a <RCCEx_GetXSPICLKFreq+0x62>
34185d44:	f7fd fb70 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34185d48:	4b2e      	ldr	r3, [pc, #184]	@ (34185e04 <RCCEx_GetXSPICLKFreq+0xfc>)
34185d4a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185d4c:	f3c3 5302 	ubfx	r3, r3, #20, #3
34185d50:	40d8      	lsrs	r0, r3
34185d52:	bd10      	pop	{r4, pc}
34185d54:	4b2e      	ldr	r3, [pc, #184]	@ (34185e10 <RCCEx_GetXSPICLKFreq+0x108>)
34185d56:	4298      	cmp	r0, r3
34185d58:	d027      	beq.n	34185daa <RCCEx_GetXSPICLKFreq+0xa2>
34185d5a:	d908      	bls.n	34185d6e <RCCEx_GetXSPICLKFreq+0x66>
34185d5c:	4b2d      	ldr	r3, [pc, #180]	@ (34185e14 <RCCEx_GetXSPICLKFreq+0x10c>)
34185d5e:	4298      	cmp	r0, r3
34185d60:	d023      	beq.n	34185daa <RCCEx_GetXSPICLKFreq+0xa2>
34185d62:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185d66:	4298      	cmp	r0, r3
34185d68:	d01f      	beq.n	34185daa <RCCEx_GetXSPICLKFreq+0xa2>
34185d6a:	2000      	movs	r0, #0
34185d6c:	bd10      	pop	{r4, pc}
34185d6e:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34185d72:	4298      	cmp	r0, r3
34185d74:	d003      	beq.n	34185d7e <RCCEx_GetXSPICLKFreq+0x76>
34185d76:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185d7a:	4298      	cmp	r0, r3
34185d7c:	d1f5      	bne.n	34185d6a <RCCEx_GetXSPICLKFreq+0x62>
34185d7e:	4b21      	ldr	r3, [pc, #132]	@ (34185e04 <RCCEx_GetXSPICLKFreq+0xfc>)
34185d80:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185d84:	f010 0004 	ands.w	r0, r0, #4
34185d88:	d0e3      	beq.n	34185d52 <RCCEx_GetXSPICLKFreq+0x4a>
34185d8a:	f8d3 00cc 	ldr.w	r0, [r3, #204]	@ 0xcc
34185d8e:	f8d3 30cc 	ldr.w	r3, [r3, #204]	@ 0xcc
34185d92:	e014      	b.n	34185dbe <RCCEx_GetXSPICLKFreq+0xb6>
34185d94:	4b20      	ldr	r3, [pc, #128]	@ (34185e18 <RCCEx_GetXSPICLKFreq+0x110>)
34185d96:	4298      	cmp	r0, r3
34185d98:	d003      	beq.n	34185da2 <RCCEx_GetXSPICLKFreq+0x9a>
34185d9a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185d9e:	4298      	cmp	r0, r3
34185da0:	d1e3      	bne.n	34185d6a <RCCEx_GetXSPICLKFreq+0x62>
34185da2:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185da6:	f7ff beab 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185daa:	4b16      	ldr	r3, [pc, #88]	@ (34185e04 <RCCEx_GetXSPICLKFreq+0xfc>)
34185dac:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185db0:	f010 0008 	ands.w	r0, r0, #8
34185db4:	d0cd      	beq.n	34185d52 <RCCEx_GetXSPICLKFreq+0x4a>
34185db6:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
34185dba:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
34185dbe:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185dc2:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185dc6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185dca:	f100 0401 	add.w	r4, r0, #1
34185dce:	d013      	beq.n	34185df8 <RCCEx_GetXSPICLKFreq+0xf0>
34185dd0:	d805      	bhi.n	34185dde <RCCEx_GetXSPICLKFreq+0xd6>
34185dd2:	b163      	cbz	r3, 34185dee <RCCEx_GetXSPICLKFreq+0xe6>
34185dd4:	f7ff fc66 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34185dd8:	fbb0 f0f4 	udiv	r0, r0, r4
34185ddc:	bd10      	pop	{r4, pc}
34185dde:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185de2:	d1c2      	bne.n	34185d6a <RCCEx_GetXSPICLKFreq+0x62>
34185de4:	f7ff fdd2 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34185de8:	fbb0 f0f4 	udiv	r0, r0, r4
34185dec:	bd10      	pop	{r4, pc}
34185dee:	f7ff fb9f 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34185df2:	fbb0 f0f4 	udiv	r0, r0, r4
34185df6:	bd10      	pop	{r4, pc}
34185df8:	f7ff fd0e 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34185dfc:	fbb0 f0f4 	udiv	r0, r0, r4
34185e00:	bd10      	pop	{r4, pc}
34185e02:	bf00      	nop
34185e04:	56028000 	.word	0x56028000
34185e08:	03020014 	.word	0x03020014
34185e0c:	03010014 	.word	0x03010014
34185e10:	03030014 	.word	0x03030014
34185e14:	03030414 	.word	0x03030414
34185e18:	03010414 	.word	0x03010414

34185e1c <RCCEx_GetOTGPHYCLKFreq>:
34185e1c:	2303      	movs	r3, #3
34185e1e:	4a36      	ldr	r2, [pc, #216]	@ (34185ef8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185e20:	b510      	push	{r4, lr}
34185e22:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
34185e26:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185e2a:	4093      	lsls	r3, r2
34185e2c:	4023      	ands	r3, r4
34185e2e:	4933      	ldr	r1, [pc, #204]	@ (34185efc <RCCEx_GetOTGPHYCLKFreq+0xe0>)
34185e30:	40d3      	lsrs	r3, r2
34185e32:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185e36:	4288      	cmp	r0, r1
34185e38:	d020      	beq.n	34185e7c <RCCEx_GetOTGPHYCLKFreq+0x60>
34185e3a:	d812      	bhi.n	34185e62 <RCCEx_GetOTGPHYCLKFreq+0x46>
34185e3c:	4b30      	ldr	r3, [pc, #192]	@ (34185f00 <RCCEx_GetOTGPHYCLKFreq+0xe4>)
34185e3e:	4298      	cmp	r0, r3
34185e40:	d043      	beq.n	34185eca <RCCEx_GetOTGPHYCLKFreq+0xae>
34185e42:	d83f      	bhi.n	34185ec4 <RCCEx_GetOTGPHYCLKFreq+0xa8>
34185e44:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185e48:	4298      	cmp	r0, r3
34185e4a:	d003      	beq.n	34185e54 <RCCEx_GetOTGPHYCLKFreq+0x38>
34185e4c:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185e50:	4298      	cmp	r0, r3
34185e52:	d111      	bne.n	34185e78 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185e54:	4b28      	ldr	r3, [pc, #160]	@ (34185ef8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185e56:	6858      	ldr	r0, [r3, #4]
34185e58:	f010 0010 	ands.w	r0, r0, #16
34185e5c:	d000      	beq.n	34185e60 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185e5e:	4829      	ldr	r0, [pc, #164]	@ (34185f04 <RCCEx_GetOTGPHYCLKFreq+0xe8>)
34185e60:	bd10      	pop	{r4, pc}
34185e62:	4b29      	ldr	r3, [pc, #164]	@ (34185f08 <RCCEx_GetOTGPHYCLKFreq+0xec>)
34185e64:	4298      	cmp	r0, r3
34185e66:	d023      	beq.n	34185eb0 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185e68:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185e6c:	4298      	cmp	r0, r3
34185e6e:	d01f      	beq.n	34185eb0 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185e70:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185e74:	4298      	cmp	r0, r3
34185e76:	d001      	beq.n	34185e7c <RCCEx_GetOTGPHYCLKFreq+0x60>
34185e78:	2000      	movs	r0, #0
34185e7a:	bd10      	pop	{r4, pc}
34185e7c:	4b1e      	ldr	r3, [pc, #120]	@ (34185ef8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185e7e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185e82:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185e86:	d0eb      	beq.n	34185e60 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185e88:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185e8c:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185e90:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185e94:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185e98:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185e9c:	f100 0401 	add.w	r4, r0, #1
34185ea0:	d024      	beq.n	34185eec <RCCEx_GetOTGPHYCLKFreq+0xd0>
34185ea2:	d81b      	bhi.n	34185edc <RCCEx_GetOTGPHYCLKFreq+0xc0>
34185ea4:	b1ab      	cbz	r3, 34185ed2 <RCCEx_GetOTGPHYCLKFreq+0xb6>
34185ea6:	f7ff fbfd 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34185eaa:	fbb0 f0f4 	udiv	r0, r0, r4
34185eae:	bd10      	pop	{r4, pc}
34185eb0:	4b11      	ldr	r3, [pc, #68]	@ (34185ef8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185eb2:	6858      	ldr	r0, [r3, #4]
34185eb4:	f010 0010 	ands.w	r0, r0, #16
34185eb8:	d0d2      	beq.n	34185e60 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185eba:	6d5b      	ldr	r3, [r3, #84]	@ 0x54
34185ebc:	065b      	lsls	r3, r3, #25
34185ebe:	d4ce      	bmi.n	34185e5e <RCCEx_GetOTGPHYCLKFreq+0x42>
34185ec0:	4812      	ldr	r0, [pc, #72]	@ (34185f0c <RCCEx_GetOTGPHYCLKFreq+0xf0>)
34185ec2:	bd10      	pop	{r4, pc}
34185ec4:	4b12      	ldr	r3, [pc, #72]	@ (34185f10 <RCCEx_GetOTGPHYCLKFreq+0xf4>)
34185ec6:	4298      	cmp	r0, r3
34185ec8:	d1d6      	bne.n	34185e78 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185eca:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185ece:	f7ff be17 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185ed2:	f7ff fb2d 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34185ed6:	fbb0 f0f4 	udiv	r0, r0, r4
34185eda:	bd10      	pop	{r4, pc}
34185edc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185ee0:	d1ca      	bne.n	34185e78 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185ee2:	f7ff fd53 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34185ee6:	fbb0 f0f4 	udiv	r0, r0, r4
34185eea:	bd10      	pop	{r4, pc}
34185eec:	f7ff fc94 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34185ef0:	fbb0 f0f4 	udiv	r0, r0, r4
34185ef4:	bd10      	pop	{r4, pc}
34185ef6:	bf00      	nop
34185ef8:	56028000 	.word	0x56028000
34185efc:	03020c14 	.word	0x03020c14
34185f00:	03010c14 	.word	0x03010c14
34185f04:	016e3600 	.word	0x016e3600
34185f08:	03030c14 	.word	0x03030c14
34185f0c:	02dc6c00 	.word	0x02dc6c00
34185f10:	03011414 	.word	0x03011414

34185f14 <RCCEx_GetUSARTCLKFreq>:
34185f14:	2307      	movs	r3, #7
34185f16:	4a86      	ldr	r2, [pc, #536]	@ (34186130 <RCCEx_GetUSARTCLKFreq+0x21c>)
34185f18:	b510      	push	{r4, lr}
34185f1a:	b2c4      	uxtb	r4, r0
34185f1c:	58a4      	ldr	r4, [r4, r2]
34185f1e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185f22:	4093      	lsls	r3, r2
34185f24:	4023      	ands	r3, r4
34185f26:	4983      	ldr	r1, [pc, #524]	@ (34186134 <RCCEx_GetUSARTCLKFreq+0x220>)
34185f28:	40d3      	lsrs	r3, r2
34185f2a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185f2e:	4288      	cmp	r0, r1
34185f30:	d063      	beq.n	34185ffa <RCCEx_GetUSARTCLKFreq+0xe6>
34185f32:	d91a      	bls.n	34185f6a <RCCEx_GetUSARTCLKFreq+0x56>
34185f34:	4b80      	ldr	r3, [pc, #512]	@ (34186138 <RCCEx_GetUSARTCLKFreq+0x224>)
34185f36:	4298      	cmp	r0, r3
34185f38:	f000 8094 	beq.w	34186064 <RCCEx_GetUSARTCLKFreq+0x150>
34185f3c:	d834      	bhi.n	34185fa8 <RCCEx_GetUSARTCLKFreq+0x94>
34185f3e:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f42:	4298      	cmp	r0, r3
34185f44:	d06e      	beq.n	34186024 <RCCEx_GetUSARTCLKFreq+0x110>
34185f46:	d863      	bhi.n	34186010 <RCCEx_GetUSARTCLKFreq+0xfc>
34185f48:	f5a3 437b 	sub.w	r3, r3, #64256	@ 0xfb00
34185f4c:	3bfc      	subs	r3, #252	@ 0xfc
34185f4e:	4298      	cmp	r0, r3
34185f50:	f000 80a4 	beq.w	3418609c <RCCEx_GetUSARTCLKFreq+0x188>
34185f54:	f200 809a 	bhi.w	3418608c <RCCEx_GetUSARTCLKFreq+0x178>
34185f58:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185f5c:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185f60:	4298      	cmp	r0, r3
34185f62:	f000 809b 	beq.w	3418609c <RCCEx_GetUSARTCLKFreq+0x188>
34185f66:	2000      	movs	r0, #0
34185f68:	bd10      	pop	{r4, pc}
34185f6a:	4b74      	ldr	r3, [pc, #464]	@ (3418613c <RCCEx_GetUSARTCLKFreq+0x228>)
34185f6c:	4298      	cmp	r0, r3
34185f6e:	f000 8081 	beq.w	34186074 <RCCEx_GetUSARTCLKFreq+0x160>
34185f72:	d833      	bhi.n	34185fdc <RCCEx_GetUSARTCLKFreq+0xc8>
34185f74:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185f78:	4298      	cmp	r0, r3
34185f7a:	d07b      	beq.n	34186074 <RCCEx_GetUSARTCLKFreq+0x160>
34185f7c:	f200 80a9 	bhi.w	341860d2 <RCCEx_GetUSARTCLKFreq+0x1be>
34185f80:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185f84:	4298      	cmp	r0, r3
34185f86:	d075      	beq.n	34186074 <RCCEx_GetUSARTCLKFreq+0x160>
34185f88:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185f8c:	4298      	cmp	r0, r3
34185f8e:	d1ea      	bne.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
34185f90:	f7fd fa4a 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34185f94:	4b6a      	ldr	r3, [pc, #424]	@ (34186140 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185f96:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185f98:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185f9a:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185f9e:	f003 0307 	and.w	r3, r3, #7
34185fa2:	40d0      	lsrs	r0, r2
34185fa4:	40d8      	lsrs	r0, r3
34185fa6:	bd10      	pop	{r4, pc}
34185fa8:	4b66      	ldr	r3, [pc, #408]	@ (34186144 <RCCEx_GetUSARTCLKFreq+0x230>)
34185faa:	4298      	cmp	r0, r3
34185fac:	d00b      	beq.n	34185fc6 <RCCEx_GetUSARTCLKFreq+0xb2>
34185fae:	d94e      	bls.n	3418604e <RCCEx_GetUSARTCLKFreq+0x13a>
34185fb0:	4b65      	ldr	r3, [pc, #404]	@ (34186148 <RCCEx_GetUSARTCLKFreq+0x234>)
34185fb2:	4298      	cmp	r0, r3
34185fb4:	d007      	beq.n	34185fc6 <RCCEx_GetUSARTCLKFreq+0xb2>
34185fb6:	f200 80ac 	bhi.w	34186112 <RCCEx_GetUSARTCLKFreq+0x1fe>
34185fba:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185fbe:	f020 0004 	bic.w	r0, r0, #4
34185fc2:	4298      	cmp	r0, r3
34185fc4:	d1cf      	bne.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
34185fc6:	4b5e      	ldr	r3, [pc, #376]	@ (34186140 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185fc8:	6858      	ldr	r0, [r3, #4]
34185fca:	f010 0008 	ands.w	r0, r0, #8
34185fce:	d0cb      	beq.n	34185f68 <RCCEx_GetUSARTCLKFreq+0x54>
34185fd0:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185fd2:	485e      	ldr	r0, [pc, #376]	@ (3418614c <RCCEx_GetUSARTCLKFreq+0x238>)
34185fd4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185fd8:	40d8      	lsrs	r0, r3
34185fda:	bd10      	pop	{r4, pc}
34185fdc:	4b5c      	ldr	r3, [pc, #368]	@ (34186150 <RCCEx_GetUSARTCLKFreq+0x23c>)
34185fde:	4298      	cmp	r0, r3
34185fe0:	d031      	beq.n	34186046 <RCCEx_GetUSARTCLKFreq+0x132>
34185fe2:	d925      	bls.n	34186030 <RCCEx_GetUSARTCLKFreq+0x11c>
34185fe4:	4b5b      	ldr	r3, [pc, #364]	@ (34186154 <RCCEx_GetUSARTCLKFreq+0x240>)
34185fe6:	4298      	cmp	r0, r3
34185fe8:	d007      	beq.n	34185ffa <RCCEx_GetUSARTCLKFreq+0xe6>
34185fea:	f200 8085 	bhi.w	341860f8 <RCCEx_GetUSARTCLKFreq+0x1e4>
34185fee:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185ff2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185ff6:	4298      	cmp	r0, r3
34185ff8:	d1b5      	bne.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
34185ffa:	4b51      	ldr	r3, [pc, #324]	@ (34186140 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185ffc:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186000:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34186004:	d0b0      	beq.n	34185f68 <RCCEx_GetUSARTCLKFreq+0x54>
34186006:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
3418600a:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
3418600e:	e050      	b.n	341860b2 <RCCEx_GetUSARTCLKFreq+0x19e>
34186010:	4b51      	ldr	r3, [pc, #324]	@ (34186158 <RCCEx_GetUSARTCLKFreq+0x244>)
34186012:	4298      	cmp	r0, r3
34186014:	d006      	beq.n	34186024 <RCCEx_GetUSARTCLKFreq+0x110>
34186016:	d874      	bhi.n	34186102 <RCCEx_GetUSARTCLKFreq+0x1ee>
34186018:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
3418601c:	f020 0004 	bic.w	r0, r0, #4
34186020:	4298      	cmp	r0, r3
34186022:	d1a0      	bne.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
34186024:	4b46      	ldr	r3, [pc, #280]	@ (34186140 <RCCEx_GetUSARTCLKFreq+0x22c>)
34186026:	6858      	ldr	r0, [r3, #4]
34186028:	f3c0 0040 	ubfx	r0, r0, #1, #1
3418602c:	03c0      	lsls	r0, r0, #15
3418602e:	bd10      	pop	{r4, pc}
34186030:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34186034:	4298      	cmp	r0, r3
34186036:	d006      	beq.n	34186046 <RCCEx_GetUSARTCLKFreq+0x132>
34186038:	d870      	bhi.n	3418611c <RCCEx_GetUSARTCLKFreq+0x208>
3418603a:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
3418603e:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186042:	4298      	cmp	r0, r3
34186044:	d18f      	bne.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
34186046:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418604a:	f7ff bd59 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418604e:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186052:	4298      	cmp	r0, r3
34186054:	d006      	beq.n	34186064 <RCCEx_GetUSARTCLKFreq+0x150>
34186056:	d858      	bhi.n	3418610a <RCCEx_GetUSARTCLKFreq+0x1f6>
34186058:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
3418605c:	f020 0004 	bic.w	r0, r0, #4
34186060:	4298      	cmp	r0, r3
34186062:	d180      	bne.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
34186064:	4b36      	ldr	r3, [pc, #216]	@ (34186140 <RCCEx_GetUSARTCLKFreq+0x22c>)
34186066:	6858      	ldr	r0, [r3, #4]
34186068:	f010 0004 	ands.w	r0, r0, #4
3418606c:	f43f af7c 	beq.w	34185f68 <RCCEx_GetUSARTCLKFreq+0x54>
34186070:	483a      	ldr	r0, [pc, #232]	@ (3418615c <RCCEx_GetUSARTCLKFreq+0x248>)
34186072:	bd10      	pop	{r4, pc}
34186074:	f7fd f9d8 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34186078:	4b31      	ldr	r3, [pc, #196]	@ (34186140 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418607a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418607c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418607e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186082:	f3c3 1302 	ubfx	r3, r3, #4, #3
34186086:	40d0      	lsrs	r0, r2
34186088:	40d8      	lsrs	r0, r3
3418608a:	bd10      	pop	{r4, pc}
3418608c:	4b34      	ldr	r3, [pc, #208]	@ (34186160 <RCCEx_GetUSARTCLKFreq+0x24c>)
3418608e:	4298      	cmp	r0, r3
34186090:	d004      	beq.n	3418609c <RCCEx_GetUSARTCLKFreq+0x188>
34186092:	f503 6340 	add.w	r3, r3, #3072	@ 0xc00
34186096:	4298      	cmp	r0, r3
34186098:	f47f af65 	bne.w	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
3418609c:	4b28      	ldr	r3, [pc, #160]	@ (34186140 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418609e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341860a2:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
341860a6:	f43f af5f 	beq.w	34185f68 <RCCEx_GetUSARTCLKFreq+0x54>
341860aa:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
341860ae:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
341860b2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341860b6:	f3c0 4007 	ubfx	r0, r0, #16, #8
341860ba:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341860be:	f100 0401 	add.w	r4, r0, #1
341860c2:	d02f      	beq.n	34186124 <RCCEx_GetUSARTCLKFreq+0x210>
341860c4:	d80f      	bhi.n	341860e6 <RCCEx_GetUSARTCLKFreq+0x1d2>
341860c6:	b14b      	cbz	r3, 341860dc <RCCEx_GetUSARTCLKFreq+0x1c8>
341860c8:	f7ff faec 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
341860cc:	fbb0 f0f4 	udiv	r0, r0, r4
341860d0:	bd10      	pop	{r4, pc}
341860d2:	4b24      	ldr	r3, [pc, #144]	@ (34186164 <RCCEx_GetUSARTCLKFreq+0x250>)
341860d4:	4298      	cmp	r0, r3
341860d6:	f43f af5b 	beq.w	34185f90 <RCCEx_GetUSARTCLKFreq+0x7c>
341860da:	e744      	b.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
341860dc:	f7ff fa28 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
341860e0:	fbb0 f0f4 	udiv	r0, r0, r4
341860e4:	bd10      	pop	{r4, pc}
341860e6:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341860ea:	f47f af3c 	bne.w	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
341860ee:	f7ff fc4d 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
341860f2:	fbb0 f0f4 	udiv	r0, r0, r4
341860f6:	bd10      	pop	{r4, pc}
341860f8:	4b1b      	ldr	r3, [pc, #108]	@ (34186168 <RCCEx_GetUSARTCLKFreq+0x254>)
341860fa:	4298      	cmp	r0, r3
341860fc:	f43f af7d 	beq.w	34185ffa <RCCEx_GetUSARTCLKFreq+0xe6>
34186100:	e731      	b.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
34186102:	4b1a      	ldr	r3, [pc, #104]	@ (3418616c <RCCEx_GetUSARTCLKFreq+0x258>)
34186104:	4298      	cmp	r0, r3
34186106:	d08d      	beq.n	34186024 <RCCEx_GetUSARTCLKFreq+0x110>
34186108:	e72d      	b.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
3418610a:	4b19      	ldr	r3, [pc, #100]	@ (34186170 <RCCEx_GetUSARTCLKFreq+0x25c>)
3418610c:	4298      	cmp	r0, r3
3418610e:	d0a9      	beq.n	34186064 <RCCEx_GetUSARTCLKFreq+0x150>
34186110:	e729      	b.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
34186112:	4b18      	ldr	r3, [pc, #96]	@ (34186174 <RCCEx_GetUSARTCLKFreq+0x260>)
34186114:	4298      	cmp	r0, r3
34186116:	f43f af56 	beq.w	34185fc6 <RCCEx_GetUSARTCLKFreq+0xb2>
3418611a:	e724      	b.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
3418611c:	4b16      	ldr	r3, [pc, #88]	@ (34186178 <RCCEx_GetUSARTCLKFreq+0x264>)
3418611e:	4298      	cmp	r0, r3
34186120:	d091      	beq.n	34186046 <RCCEx_GetUSARTCLKFreq+0x132>
34186122:	e720      	b.n	34185f66 <RCCEx_GetUSARTCLKFreq+0x52>
34186124:	f7ff fb78 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34186128:	fbb0 f0f4 	udiv	r0, r0, r4
3418612c:	bd10      	pop	{r4, pc}
3418612e:	bf00      	nop
34186130:	56028144 	.word	0x56028144
34186134:	07021430 	.word	0x07021430
34186138:	07050030 	.word	0x07050030
3418613c:	07001430 	.word	0x07001430
34186140:	56028000 	.word	0x56028000
34186144:	07060030 	.word	0x07060030
34186148:	07060830 	.word	0x07060830
3418614c:	03d09000 	.word	0x03d09000
34186150:	07011430 	.word	0x07011430
34186154:	07020434 	.word	0x07020434
34186158:	07040830 	.word	0x07040830
3418615c:	003d0900 	.word	0x003d0900
34186160:	07030830 	.word	0x07030830
34186164:	07000830 	.word	0x07000830
34186168:	07020830 	.word	0x07020830
3418616c:	07041430 	.word	0x07041430
34186170:	07051430 	.word	0x07051430
34186174:	07061430 	.word	0x07061430
34186178:	07010830 	.word	0x07010830

3418617c <RCCEx_GetUARTCLKFreq>:
3418617c:	2307      	movs	r3, #7
3418617e:	4a88      	ldr	r2, [pc, #544]	@ (341863a0 <RCCEx_GetUARTCLKFreq+0x224>)
34186180:	b510      	push	{r4, lr}
34186182:	b2c4      	uxtb	r4, r0
34186184:	58a4      	ldr	r4, [r4, r2]
34186186:	f3c0 2204 	ubfx	r2, r0, #8, #5
3418618a:	4093      	lsls	r3, r2
3418618c:	4023      	ands	r3, r4
3418618e:	4985      	ldr	r1, [pc, #532]	@ (341863a4 <RCCEx_GetUARTCLKFreq+0x228>)
34186190:	40d3      	lsrs	r3, r2
34186192:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186196:	4288      	cmp	r0, r1
34186198:	d073      	beq.n	34186282 <RCCEx_GetUARTCLKFreq+0x106>
3418619a:	d926      	bls.n	341861ea <RCCEx_GetUARTCLKFreq+0x6e>
3418619c:	4b82      	ldr	r3, [pc, #520]	@ (341863a8 <RCCEx_GetUARTCLKFreq+0x22c>)
3418619e:	4298      	cmp	r0, r3
341861a0:	f000 80b5 	beq.w	3418630e <RCCEx_GetUARTCLKFreq+0x192>
341861a4:	d83f      	bhi.n	34186226 <RCCEx_GetUARTCLKFreq+0xaa>
341861a6:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341861aa:	4298      	cmp	r0, r3
341861ac:	f000 80c2 	beq.w	34186334 <RCCEx_GetUARTCLKFreq+0x1b8>
341861b0:	f200 80b4 	bhi.w	3418631c <RCCEx_GetUARTCLKFreq+0x1a0>
341861b4:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
341861b8:	3b04      	subs	r3, #4
341861ba:	4298      	cmp	r0, r3
341861bc:	d00a      	beq.n	341861d4 <RCCEx_GetUARTCLKFreq+0x58>
341861be:	f200 80bf 	bhi.w	34186340 <RCCEx_GetUARTCLKFreq+0x1c4>
341861c2:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
341861c6:	4298      	cmp	r0, r3
341861c8:	d004      	beq.n	341861d4 <RCCEx_GetUARTCLKFreq+0x58>
341861ca:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
341861ce:	4298      	cmp	r0, r3
341861d0:	f040 80bc 	bne.w	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
341861d4:	4b75      	ldr	r3, [pc, #468]	@ (341863ac <RCCEx_GetUARTCLKFreq+0x230>)
341861d6:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341861da:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
341861de:	d021      	beq.n	34186224 <RCCEx_GetUARTCLKFreq+0xa8>
341861e0:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
341861e4:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
341861e8:	e055      	b.n	34186296 <RCCEx_GetUARTCLKFreq+0x11a>
341861ea:	4b71      	ldr	r3, [pc, #452]	@ (341863b0 <RCCEx_GetUARTCLKFreq+0x234>)
341861ec:	4298      	cmp	r0, r3
341861ee:	d00e      	beq.n	3418620e <RCCEx_GetUARTCLKFreq+0x92>
341861f0:	d836      	bhi.n	34186260 <RCCEx_GetUARTCLKFreq+0xe4>
341861f2:	4b70      	ldr	r3, [pc, #448]	@ (341863b4 <RCCEx_GetUARTCLKFreq+0x238>)
341861f4:	4298      	cmp	r0, r3
341861f6:	d05f      	beq.n	341862b8 <RCCEx_GetUARTCLKFreq+0x13c>
341861f8:	f603 73fc 	addw	r3, r3, #4092	@ 0xffc
341861fc:	f420 6200 	bic.w	r2, r0, #2048	@ 0x800
34186200:	429a      	cmp	r2, r3
34186202:	d004      	beq.n	3418620e <RCCEx_GetUARTCLKFreq+0x92>
34186204:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34186208:	4298      	cmp	r0, r3
3418620a:	f040 809f 	bne.w	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
3418620e:	f7fd f90b 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34186212:	4b66      	ldr	r3, [pc, #408]	@ (341863ac <RCCEx_GetUARTCLKFreq+0x230>)
34186214:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186216:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186218:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418621c:	f003 0307 	and.w	r3, r3, #7
34186220:	40d0      	lsrs	r0, r2
34186222:	40d8      	lsrs	r0, r3
34186224:	bd10      	pop	{r4, pc}
34186226:	4b64      	ldr	r3, [pc, #400]	@ (341863b8 <RCCEx_GetUARTCLKFreq+0x23c>)
34186228:	4298      	cmp	r0, r3
3418622a:	d00e      	beq.n	3418624a <RCCEx_GetUARTCLKFreq+0xce>
3418622c:	d961      	bls.n	341862f2 <RCCEx_GetUARTCLKFreq+0x176>
3418622e:	4b63      	ldr	r3, [pc, #396]	@ (341863bc <RCCEx_GetUARTCLKFreq+0x240>)
34186230:	4298      	cmp	r0, r3
34186232:	d00a      	beq.n	3418624a <RCCEx_GetUARTCLKFreq+0xce>
34186234:	f200 8099 	bhi.w	3418636a <RCCEx_GetUARTCLKFreq+0x1ee>
34186238:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
3418623c:	4298      	cmp	r0, r3
3418623e:	d004      	beq.n	3418624a <RCCEx_GetUARTCLKFreq+0xce>
34186240:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186244:	4298      	cmp	r0, r3
34186246:	f040 8081 	bne.w	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
3418624a:	4b58      	ldr	r3, [pc, #352]	@ (341863ac <RCCEx_GetUARTCLKFreq+0x230>)
3418624c:	6858      	ldr	r0, [r3, #4]
3418624e:	f010 0008 	ands.w	r0, r0, #8
34186252:	d0e7      	beq.n	34186224 <RCCEx_GetUARTCLKFreq+0xa8>
34186254:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34186256:	485a      	ldr	r0, [pc, #360]	@ (341863c0 <RCCEx_GetUARTCLKFreq+0x244>)
34186258:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418625c:	40d8      	lsrs	r0, r3
3418625e:	bd10      	pop	{r4, pc}
34186260:	4b58      	ldr	r3, [pc, #352]	@ (341863c4 <RCCEx_GetUARTCLKFreq+0x248>)
34186262:	4298      	cmp	r0, r3
34186264:	d041      	beq.n	341862ea <RCCEx_GetUARTCLKFreq+0x16e>
34186266:	d933      	bls.n	341862d0 <RCCEx_GetUARTCLKFreq+0x154>
34186268:	4b57      	ldr	r3, [pc, #348]	@ (341863c8 <RCCEx_GetUARTCLKFreq+0x24c>)
3418626a:	4298      	cmp	r0, r3
3418626c:	d009      	beq.n	34186282 <RCCEx_GetUARTCLKFreq+0x106>
3418626e:	f200 8085 	bhi.w	3418637c <RCCEx_GetUARTCLKFreq+0x200>
34186272:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34186276:	4298      	cmp	r0, r3
34186278:	d003      	beq.n	34186282 <RCCEx_GetUARTCLKFreq+0x106>
3418627a:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
3418627e:	4298      	cmp	r0, r3
34186280:	d164      	bne.n	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
34186282:	4b4a      	ldr	r3, [pc, #296]	@ (341863ac <RCCEx_GetUARTCLKFreq+0x230>)
34186284:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186288:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
3418628c:	d0ca      	beq.n	34186224 <RCCEx_GetUARTCLKFreq+0xa8>
3418628e:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34186292:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34186296:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418629a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418629e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341862a2:	f100 0401 	add.w	r4, r0, #1
341862a6:	d076      	beq.n	34186396 <RCCEx_GetUARTCLKFreq+0x21a>
341862a8:	d857      	bhi.n	3418635a <RCCEx_GetUARTCLKFreq+0x1de>
341862aa:	2b00      	cmp	r3, #0
341862ac:	d050      	beq.n	34186350 <RCCEx_GetUARTCLKFreq+0x1d4>
341862ae:	f7ff f9f9 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
341862b2:	fbb0 f0f4 	udiv	r0, r0, r4
341862b6:	bd10      	pop	{r4, pc}
341862b8:	f7fd f8b6 	bl	34183428 <HAL_RCC_GetSysClockFreq>
341862bc:	4b3b      	ldr	r3, [pc, #236]	@ (341863ac <RCCEx_GetUARTCLKFreq+0x230>)
341862be:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341862c0:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341862c2:	f3c2 5202 	ubfx	r2, r2, #20, #3
341862c6:	f3c3 1302 	ubfx	r3, r3, #4, #3
341862ca:	40d0      	lsrs	r0, r2
341862cc:	40d8      	lsrs	r0, r3
341862ce:	bd10      	pop	{r4, pc}
341862d0:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341862d4:	4298      	cmp	r0, r3
341862d6:	d008      	beq.n	341862ea <RCCEx_GetUARTCLKFreq+0x16e>
341862d8:	d84c      	bhi.n	34186374 <RCCEx_GetUARTCLKFreq+0x1f8>
341862da:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
341862de:	4298      	cmp	r0, r3
341862e0:	d003      	beq.n	341862ea <RCCEx_GetUARTCLKFreq+0x16e>
341862e2:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
341862e6:	4298      	cmp	r0, r3
341862e8:	d130      	bne.n	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
341862ea:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341862ee:	f7ff bc07 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
341862f2:	f5a3 4368 	sub.w	r3, r3, #59392	@ 0xe800
341862f6:	3b04      	subs	r3, #4
341862f8:	4298      	cmp	r0, r3
341862fa:	d008      	beq.n	3418630e <RCCEx_GetUARTCLKFreq+0x192>
341862fc:	d847      	bhi.n	3418638e <RCCEx_GetUARTCLKFreq+0x212>
341862fe:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186302:	4298      	cmp	r0, r3
34186304:	d003      	beq.n	3418630e <RCCEx_GetUARTCLKFreq+0x192>
34186306:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418630a:	4298      	cmp	r0, r3
3418630c:	d11e      	bne.n	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
3418630e:	4b27      	ldr	r3, [pc, #156]	@ (341863ac <RCCEx_GetUARTCLKFreq+0x230>)
34186310:	6858      	ldr	r0, [r3, #4]
34186312:	f010 0004 	ands.w	r0, r0, #4
34186316:	d085      	beq.n	34186224 <RCCEx_GetUARTCLKFreq+0xa8>
34186318:	482c      	ldr	r0, [pc, #176]	@ (341863cc <RCCEx_GetUARTCLKFreq+0x250>)
3418631a:	bd10      	pop	{r4, pc}
3418631c:	4b2c      	ldr	r3, [pc, #176]	@ (341863d0 <RCCEx_GetUARTCLKFreq+0x254>)
3418631e:	4298      	cmp	r0, r3
34186320:	d008      	beq.n	34186334 <RCCEx_GetUARTCLKFreq+0x1b8>
34186322:	d830      	bhi.n	34186386 <RCCEx_GetUARTCLKFreq+0x20a>
34186324:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186328:	4298      	cmp	r0, r3
3418632a:	d003      	beq.n	34186334 <RCCEx_GetUARTCLKFreq+0x1b8>
3418632c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186330:	4298      	cmp	r0, r3
34186332:	d10b      	bne.n	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
34186334:	4b1d      	ldr	r3, [pc, #116]	@ (341863ac <RCCEx_GetUARTCLKFreq+0x230>)
34186336:	6858      	ldr	r0, [r3, #4]
34186338:	f3c0 0040 	ubfx	r0, r0, #1, #1
3418633c:	03c0      	lsls	r0, r0, #15
3418633e:	bd10      	pop	{r4, pc}
34186340:	4b24      	ldr	r3, [pc, #144]	@ (341863d4 <RCCEx_GetUARTCLKFreq+0x258>)
34186342:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186346:	4298      	cmp	r0, r3
34186348:	f43f af44 	beq.w	341861d4 <RCCEx_GetUARTCLKFreq+0x58>
3418634c:	2000      	movs	r0, #0
3418634e:	bd10      	pop	{r4, pc}
34186350:	f7ff f8ee 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34186354:	fbb0 f0f4 	udiv	r0, r0, r4
34186358:	bd10      	pop	{r4, pc}
3418635a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418635e:	d1f5      	bne.n	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
34186360:	f7ff fb14 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34186364:	fbb0 f0f4 	udiv	r0, r0, r4
34186368:	bd10      	pop	{r4, pc}
3418636a:	4b1b      	ldr	r3, [pc, #108]	@ (341863d8 <RCCEx_GetUARTCLKFreq+0x25c>)
3418636c:	4298      	cmp	r0, r3
3418636e:	f43f af6c 	beq.w	3418624a <RCCEx_GetUARTCLKFreq+0xce>
34186372:	e7eb      	b.n	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
34186374:	4b19      	ldr	r3, [pc, #100]	@ (341863dc <RCCEx_GetUARTCLKFreq+0x260>)
34186376:	4298      	cmp	r0, r3
34186378:	d0b7      	beq.n	341862ea <RCCEx_GetUARTCLKFreq+0x16e>
3418637a:	e7e7      	b.n	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
3418637c:	4b18      	ldr	r3, [pc, #96]	@ (341863e0 <RCCEx_GetUARTCLKFreq+0x264>)
3418637e:	4298      	cmp	r0, r3
34186380:	f43f af7f 	beq.w	34186282 <RCCEx_GetUARTCLKFreq+0x106>
34186384:	e7e2      	b.n	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
34186386:	4b17      	ldr	r3, [pc, #92]	@ (341863e4 <RCCEx_GetUARTCLKFreq+0x268>)
34186388:	4298      	cmp	r0, r3
3418638a:	d0d3      	beq.n	34186334 <RCCEx_GetUARTCLKFreq+0x1b8>
3418638c:	e7de      	b.n	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
3418638e:	4b16      	ldr	r3, [pc, #88]	@ (341863e8 <RCCEx_GetUARTCLKFreq+0x26c>)
34186390:	4298      	cmp	r0, r3
34186392:	d0bc      	beq.n	3418630e <RCCEx_GetUARTCLKFreq+0x192>
34186394:	e7da      	b.n	3418634c <RCCEx_GetUARTCLKFreq+0x1d0>
34186396:	f7ff fa3f 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
3418639a:	fbb0 f0f4 	udiv	r0, r0, r4
3418639e:	bd10      	pop	{r4, pc}
341863a0:	56028144 	.word	0x56028144
341863a4:	07021c30 	.word	0x07021c30
341863a8:	07050034 	.word	0x07050034
341863ac:	56028000 	.word	0x56028000
341863b0:	07001c30 	.word	0x07001c30
341863b4:	07000034 	.word	0x07000034
341863b8:	07060034 	.word	0x07060034
341863bc:	07061830 	.word	0x07061830
341863c0:	03d09000 	.word	0x03d09000
341863c4:	07011c30 	.word	0x07011c30
341863c8:	07021030 	.word	0x07021030
341863cc:	003d0900 	.word	0x003d0900
341863d0:	07041830 	.word	0x07041830
341863d4:	07031830 	.word	0x07031830
341863d8:	07061c30 	.word	0x07061c30
341863dc:	07011830 	.word	0x07011830
341863e0:	07021830 	.word	0x07021830
341863e4:	07041c30 	.word	0x07041c30
341863e8:	07051c30 	.word	0x07051c30

341863ec <RCCEx_GetSPICLKFreq>:
341863ec:	b538      	push	{r3, r4, r5, lr}
341863ee:	2307      	movs	r3, #7
341863f0:	4ca1      	ldr	r4, [pc, #644]	@ (34186678 <RCCEx_GetSPICLKFreq+0x28c>)
341863f2:	f3c0 2204 	ubfx	r2, r0, #8, #5
341863f6:	f8d4 5164 	ldr.w	r5, [r4, #356]	@ 0x164
341863fa:	4093      	lsls	r3, r2
341863fc:	402b      	ands	r3, r5
341863fe:	499f      	ldr	r1, [pc, #636]	@ (3418667c <RCCEx_GetSPICLKFreq+0x290>)
34186400:	40d3      	lsrs	r3, r2
34186402:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186406:	4288      	cmp	r0, r1
34186408:	d060      	beq.n	341864cc <RCCEx_GetSPICLKFreq+0xe0>
3418640a:	d81f      	bhi.n	3418644c <RCCEx_GetSPICLKFreq+0x60>
3418640c:	4b9c      	ldr	r3, [pc, #624]	@ (34186680 <RCCEx_GetSPICLKFreq+0x294>)
3418640e:	4298      	cmp	r0, r3
34186410:	f000 80a2 	beq.w	34186558 <RCCEx_GetSPICLKFreq+0x16c>
34186414:	d97d      	bls.n	34186512 <RCCEx_GetSPICLKFreq+0x126>
34186416:	4b9b      	ldr	r3, [pc, #620]	@ (34186684 <RCCEx_GetSPICLKFreq+0x298>)
34186418:	4298      	cmp	r0, r3
3418641a:	f000 80bd 	beq.w	34186598 <RCCEx_GetSPICLKFreq+0x1ac>
3418641e:	d860      	bhi.n	341864e2 <RCCEx_GetSPICLKFreq+0xf6>
34186420:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186424:	4298      	cmp	r0, r3
34186426:	d00d      	beq.n	34186444 <RCCEx_GetSPICLKFreq+0x58>
34186428:	f240 8101 	bls.w	3418662e <RCCEx_GetSPICLKFreq+0x242>
3418642c:	4b96      	ldr	r3, [pc, #600]	@ (34186688 <RCCEx_GetSPICLKFreq+0x29c>)
3418642e:	4298      	cmp	r0, r3
34186430:	d008      	beq.n	34186444 <RCCEx_GetSPICLKFreq+0x58>
34186432:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
34186436:	4298      	cmp	r0, r3
34186438:	f000 80ae 	beq.w	34186598 <RCCEx_GetSPICLKFreq+0x1ac>
3418643c:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34186440:	4298      	cmp	r0, r3
34186442:	d137      	bne.n	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
34186444:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186448:	f7ff bb5a 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418644c:	4b8f      	ldr	r3, [pc, #572]	@ (3418668c <RCCEx_GetSPICLKFreq+0x2a0>)
3418644e:	4298      	cmp	r0, r3
34186450:	f000 8097 	beq.w	34186582 <RCCEx_GetSPICLKFreq+0x196>
34186454:	d81e      	bhi.n	34186494 <RCCEx_GetSPICLKFreq+0xa8>
34186456:	f5a3 33fa 	sub.w	r3, r3, #128000	@ 0x1f400
3418645a:	4298      	cmp	r0, r3
3418645c:	d036      	beq.n	341864cc <RCCEx_GetSPICLKFreq+0xe0>
3418645e:	d92b      	bls.n	341864b8 <RCCEx_GetSPICLKFreq+0xcc>
34186460:	4b8b      	ldr	r3, [pc, #556]	@ (34186690 <RCCEx_GetSPICLKFreq+0x2a4>)
34186462:	4298      	cmp	r0, r3
34186464:	d00f      	beq.n	34186486 <RCCEx_GetSPICLKFreq+0x9a>
34186466:	f200 80d5 	bhi.w	34186614 <RCCEx_GetSPICLKFreq+0x228>
3418646a:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
3418646e:	4298      	cmp	r0, r3
34186470:	d009      	beq.n	34186486 <RCCEx_GetSPICLKFreq+0x9a>
34186472:	f200 80fc 	bhi.w	3418666e <RCCEx_GetSPICLKFreq+0x282>
34186476:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
3418647a:	4298      	cmp	r0, r3
3418647c:	d003      	beq.n	34186486 <RCCEx_GetSPICLKFreq+0x9a>
3418647e:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186482:	4298      	cmp	r0, r3
34186484:	d116      	bne.n	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
34186486:	4b7c      	ldr	r3, [pc, #496]	@ (34186678 <RCCEx_GetSPICLKFreq+0x28c>)
34186488:	6858      	ldr	r0, [r3, #4]
3418648a:	f010 0004 	ands.w	r0, r0, #4
3418648e:	d000      	beq.n	34186492 <RCCEx_GetSPICLKFreq+0xa6>
34186490:	4880      	ldr	r0, [pc, #512]	@ (34186694 <RCCEx_GetSPICLKFreq+0x2a8>)
34186492:	bd38      	pop	{r3, r4, r5, pc}
34186494:	4b80      	ldr	r3, [pc, #512]	@ (34186698 <RCCEx_GetSPICLKFreq+0x2ac>)
34186496:	4298      	cmp	r0, r3
34186498:	d034      	beq.n	34186504 <RCCEx_GetSPICLKFreq+0x118>
3418649a:	d830      	bhi.n	341864fe <RCCEx_GetSPICLKFreq+0x112>
3418649c:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341864a0:	4298      	cmp	r0, r3
341864a2:	f000 80ac 	beq.w	341865fe <RCCEx_GetSPICLKFreq+0x212>
341864a6:	d962      	bls.n	3418656e <RCCEx_GetSPICLKFreq+0x182>
341864a8:	4b7c      	ldr	r3, [pc, #496]	@ (3418669c <RCCEx_GetSPICLKFreq+0x2b0>)
341864aa:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341864ae:	4298      	cmp	r0, r3
341864b0:	f000 80a5 	beq.w	341865fe <RCCEx_GetSPICLKFreq+0x212>
341864b4:	2000      	movs	r0, #0
341864b6:	bd38      	pop	{r3, r4, r5, pc}
341864b8:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341864bc:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341864c0:	429a      	cmp	r2, r3
341864c2:	d03f      	beq.n	34186544 <RCCEx_GetSPICLKFreq+0x158>
341864c4:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341864c8:	4298      	cmp	r0, r3
341864ca:	d1f3      	bne.n	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
341864cc:	4b6a      	ldr	r3, [pc, #424]	@ (34186678 <RCCEx_GetSPICLKFreq+0x28c>)
341864ce:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341864d2:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
341864d6:	d0dc      	beq.n	34186492 <RCCEx_GetSPICLKFreq+0xa6>
341864d8:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
341864dc:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
341864e0:	e065      	b.n	341865ae <RCCEx_GetSPICLKFreq+0x1c2>
341864e2:	4b6f      	ldr	r3, [pc, #444]	@ (341866a0 <RCCEx_GetSPICLKFreq+0x2b4>)
341864e4:	4298      	cmp	r0, r3
341864e6:	d0f1      	beq.n	341864cc <RCCEx_GetSPICLKFreq+0xe0>
341864e8:	f200 808b 	bhi.w	34186602 <RCCEx_GetSPICLKFreq+0x216>
341864ec:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341864f0:	4298      	cmp	r0, r3
341864f2:	d051      	beq.n	34186598 <RCCEx_GetSPICLKFreq+0x1ac>
341864f4:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341864f8:	4298      	cmp	r0, r3
341864fa:	d0e7      	beq.n	341864cc <RCCEx_GetSPICLKFreq+0xe0>
341864fc:	e7da      	b.n	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
341864fe:	4b69      	ldr	r3, [pc, #420]	@ (341866a4 <RCCEx_GetSPICLKFreq+0x2b8>)
34186500:	4298      	cmp	r0, r3
34186502:	d177      	bne.n	341865f4 <RCCEx_GetSPICLKFreq+0x208>
34186504:	4b5c      	ldr	r3, [pc, #368]	@ (34186678 <RCCEx_GetSPICLKFreq+0x28c>)
34186506:	6858      	ldr	r0, [r3, #4]
34186508:	f010 0010 	ands.w	r0, r0, #16
3418650c:	d0c1      	beq.n	34186492 <RCCEx_GetSPICLKFreq+0xa6>
3418650e:	4866      	ldr	r0, [pc, #408]	@ (341866a8 <RCCEx_GetSPICLKFreq+0x2bc>)
34186510:	bd38      	pop	{r3, r4, r5, pc}
34186512:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186516:	4298      	cmp	r0, r3
34186518:	d008      	beq.n	3418652c <RCCEx_GetSPICLKFreq+0x140>
3418651a:	d859      	bhi.n	341865d0 <RCCEx_GetSPICLKFreq+0x1e4>
3418651c:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186520:	4298      	cmp	r0, r3
34186522:	d05b      	beq.n	341865dc <RCCEx_GetSPICLKFreq+0x1f0>
34186524:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186528:	4298      	cmp	r0, r3
3418652a:	d1c3      	bne.n	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
3418652c:	f7fc ff7c 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34186530:	4b51      	ldr	r3, [pc, #324]	@ (34186678 <RCCEx_GetSPICLKFreq+0x28c>)
34186532:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186534:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186536:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418653a:	f003 0307 	and.w	r3, r3, #7
3418653e:	40d0      	lsrs	r0, r2
34186540:	40d8      	lsrs	r0, r3
34186542:	bd38      	pop	{r3, r4, r5, pc}
34186544:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186548:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
3418654c:	d0a1      	beq.n	34186492 <RCCEx_GetSPICLKFreq+0xa6>
3418654e:	f8d4 00f8 	ldr.w	r0, [r4, #248]	@ 0xf8
34186552:	f8d4 30f8 	ldr.w	r3, [r4, #248]	@ 0xf8
34186556:	e02a      	b.n	341865ae <RCCEx_GetSPICLKFreq+0x1c2>
34186558:	f7fc ff66 	bl	34183428 <HAL_RCC_GetSysClockFreq>
3418655c:	6a62      	ldr	r2, [r4, #36]	@ 0x24
3418655e:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186560:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186564:	40d0      	lsrs	r0, r2
34186566:	f3c3 3302 	ubfx	r3, r3, #12, #3
3418656a:	40d8      	lsrs	r0, r3
3418656c:	bd38      	pop	{r3, r4, r5, pc}
3418656e:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186572:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186576:	429a      	cmp	r2, r3
34186578:	d003      	beq.n	34186582 <RCCEx_GetSPICLKFreq+0x196>
3418657a:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
3418657e:	4298      	cmp	r0, r3
34186580:	d198      	bne.n	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
34186582:	4b3d      	ldr	r3, [pc, #244]	@ (34186678 <RCCEx_GetSPICLKFreq+0x28c>)
34186584:	6858      	ldr	r0, [r3, #4]
34186586:	f010 0008 	ands.w	r0, r0, #8
3418658a:	d082      	beq.n	34186492 <RCCEx_GetSPICLKFreq+0xa6>
3418658c:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
3418658e:	4847      	ldr	r0, [pc, #284]	@ (341866ac <RCCEx_GetSPICLKFreq+0x2c0>)
34186590:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186594:	40d8      	lsrs	r0, r3
34186596:	bd38      	pop	{r3, r4, r5, pc}
34186598:	4b37      	ldr	r3, [pc, #220]	@ (34186678 <RCCEx_GetSPICLKFreq+0x28c>)
3418659a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418659e:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
341865a2:	f43f af76 	beq.w	34186492 <RCCEx_GetSPICLKFreq+0xa6>
341865a6:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
341865aa:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
341865ae:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341865b2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341865b6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341865ba:	f100 0401 	add.w	r4, r0, #1
341865be:	d04c      	beq.n	3418665a <RCCEx_GetSPICLKFreq+0x26e>
341865c0:	d842      	bhi.n	34186648 <RCCEx_GetSPICLKFreq+0x25c>
341865c2:	2b00      	cmp	r3, #0
341865c4:	d04e      	beq.n	34186664 <RCCEx_GetSPICLKFreq+0x278>
341865c6:	f7ff f86d 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
341865ca:	fbb0 f0f4 	udiv	r0, r0, r4
341865ce:	bd38      	pop	{r3, r4, r5, pc}
341865d0:	4b37      	ldr	r3, [pc, #220]	@ (341866b0 <RCCEx_GetSPICLKFreq+0x2c4>)
341865d2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341865d6:	4298      	cmp	r0, r3
341865d8:	f47f af6c 	bne.w	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
341865dc:	f7fc ff24 	bl	34183428 <HAL_RCC_GetSysClockFreq>
341865e0:	4b25      	ldr	r3, [pc, #148]	@ (34186678 <RCCEx_GetSPICLKFreq+0x28c>)
341865e2:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341865e4:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341865e6:	f3c2 5202 	ubfx	r2, r2, #20, #3
341865ea:	f3c3 1302 	ubfx	r3, r3, #4, #3
341865ee:	40d0      	lsrs	r0, r2
341865f0:	40d8      	lsrs	r0, r3
341865f2:	bd38      	pop	{r3, r4, r5, pc}
341865f4:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341865f8:	4298      	cmp	r0, r3
341865fa:	f47f af5b 	bne.w	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
341865fe:	482d      	ldr	r0, [pc, #180]	@ (341866b4 <RCCEx_GetSPICLKFreq+0x2c8>)
34186600:	bd38      	pop	{r3, r4, r5, pc}
34186602:	4b2d      	ldr	r3, [pc, #180]	@ (341866b8 <RCCEx_GetSPICLKFreq+0x2cc>)
34186604:	4298      	cmp	r0, r3
34186606:	d0c7      	beq.n	34186598 <RCCEx_GetSPICLKFreq+0x1ac>
34186608:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
3418660c:	4298      	cmp	r0, r3
3418660e:	f43f af5d 	beq.w	341864cc <RCCEx_GetSPICLKFreq+0xe0>
34186612:	e74f      	b.n	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
34186614:	4b29      	ldr	r3, [pc, #164]	@ (341866bc <RCCEx_GetSPICLKFreq+0x2d0>)
34186616:	4298      	cmp	r0, r3
34186618:	d0b3      	beq.n	34186582 <RCCEx_GetSPICLKFreq+0x196>
3418661a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418661e:	4298      	cmp	r0, r3
34186620:	d0af      	beq.n	34186582 <RCCEx_GetSPICLKFreq+0x196>
34186622:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34186626:	4298      	cmp	r0, r3
34186628:	f43f af2d 	beq.w	34186486 <RCCEx_GetSPICLKFreq+0x9a>
3418662c:	e742      	b.n	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
3418662e:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186632:	4298      	cmp	r0, r3
34186634:	f43f af06 	beq.w	34186444 <RCCEx_GetSPICLKFreq+0x58>
34186638:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
3418663c:	f420 6000 	bic.w	r0, r0, #2048	@ 0x800
34186640:	4298      	cmp	r0, r3
34186642:	f47f af37 	bne.w	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
34186646:	e6fd      	b.n	34186444 <RCCEx_GetSPICLKFreq+0x58>
34186648:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418664c:	f47f af32 	bne.w	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
34186650:	f7ff f99c 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34186654:	fbb0 f0f4 	udiv	r0, r0, r4
34186658:	bd38      	pop	{r3, r4, r5, pc}
3418665a:	f7ff f8dd 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
3418665e:	fbb0 f0f4 	udiv	r0, r0, r4
34186662:	bd38      	pop	{r3, r4, r5, pc}
34186664:	f7fe ff64 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34186668:	fbb0 f0f4 	udiv	r0, r0, r4
3418666c:	bd38      	pop	{r3, r4, r5, pc}
3418666e:	4b14      	ldr	r3, [pc, #80]	@ (341866c0 <RCCEx_GetSPICLKFreq+0x2d4>)
34186670:	4298      	cmp	r0, r3
34186672:	f43f af08 	beq.w	34186486 <RCCEx_GetSPICLKFreq+0x9a>
34186676:	e71d      	b.n	341864b4 <RCCEx_GetSPICLKFreq+0xc8>
34186678:	56028000 	.word	0x56028000
3418667c:	07030820 	.word	0x07030820
34186680:	07001820 	.word	0x07001820
34186684:	07020820 	.word	0x07020820
34186688:	07011820 	.word	0x07011820
3418668c:	07050c20 	.word	0x07050c20
34186690:	07041420 	.word	0x07041420
34186694:	003d0900 	.word	0x003d0900
34186698:	07061020 	.word	0x07061020
3418669c:	07060820 	.word	0x07060820
341866a0:	07021420 	.word	0x07021420
341866a4:	07061420 	.word	0x07061420
341866a8:	02dc6c00 	.word	0x02dc6c00
341866ac:	03d09000 	.word	0x03d09000
341866b0:	07001020 	.word	0x07001020
341866b4:	00bb8000 	.word	0x00bb8000
341866b8:	07021820 	.word	0x07021820
341866bc:	07050420 	.word	0x07050420
341866c0:	07041020 	.word	0x07041020

341866c4 <RCCEx_GetSAICLKFreq>:
341866c4:	2307      	movs	r3, #7
341866c6:	4a55      	ldr	r2, [pc, #340]	@ (3418681c <RCCEx_GetSAICLKFreq+0x158>)
341866c8:	b510      	push	{r4, lr}
341866ca:	f8d2 415c 	ldr.w	r4, [r2, #348]	@ 0x15c
341866ce:	f3c0 2204 	ubfx	r2, r0, #8, #5
341866d2:	4093      	lsls	r3, r2
341866d4:	4023      	ands	r3, r4
341866d6:	4952      	ldr	r1, [pc, #328]	@ (34186820 <RCCEx_GetSAICLKFreq+0x15c>)
341866d8:	40d3      	lsrs	r3, r2
341866da:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341866de:	4288      	cmp	r0, r1
341866e0:	d03a      	beq.n	34186758 <RCCEx_GetSAICLKFreq+0x94>
341866e2:	d81c      	bhi.n	3418671e <RCCEx_GetSAICLKFreq+0x5a>
341866e4:	4b4f      	ldr	r3, [pc, #316]	@ (34186824 <RCCEx_GetSAICLKFreq+0x160>)
341866e6:	4298      	cmp	r0, r3
341866e8:	d04f      	beq.n	3418678a <RCCEx_GetSAICLKFreq+0xc6>
341866ea:	d843      	bhi.n	34186774 <RCCEx_GetSAICLKFreq+0xb0>
341866ec:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341866f0:	4298      	cmp	r0, r3
341866f2:	d03b      	beq.n	3418676c <RCCEx_GetSAICLKFreq+0xa8>
341866f4:	d837      	bhi.n	34186766 <RCCEx_GetSAICLKFreq+0xa2>
341866f6:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341866fa:	4298      	cmp	r0, r3
341866fc:	d003      	beq.n	34186706 <RCCEx_GetSAICLKFreq+0x42>
341866fe:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186702:	4298      	cmp	r0, r3
34186704:	d15b      	bne.n	341867be <RCCEx_GetSAICLKFreq+0xfa>
34186706:	f7fc fe8f 	bl	34183428 <HAL_RCC_GetSysClockFreq>
3418670a:	4b44      	ldr	r3, [pc, #272]	@ (3418681c <RCCEx_GetSAICLKFreq+0x158>)
3418670c:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418670e:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186710:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186714:	f3c3 1302 	ubfx	r3, r3, #4, #3
34186718:	40d0      	lsrs	r0, r2
3418671a:	40d8      	lsrs	r0, r3
3418671c:	bd10      	pop	{r4, pc}
3418671e:	4b42      	ldr	r3, [pc, #264]	@ (34186828 <RCCEx_GetSAICLKFreq+0x164>)
34186720:	4298      	cmp	r0, r3
34186722:	d00b      	beq.n	3418673c <RCCEx_GetSAICLKFreq+0x78>
34186724:	d90c      	bls.n	34186740 <RCCEx_GetSAICLKFreq+0x7c>
34186726:	4b41      	ldr	r3, [pc, #260]	@ (3418682c <RCCEx_GetSAICLKFreq+0x168>)
34186728:	4298      	cmp	r0, r3
3418672a:	d055      	beq.n	341867d8 <RCCEx_GetSAICLKFreq+0x114>
3418672c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186730:	4298      	cmp	r0, r3
34186732:	d051      	beq.n	341867d8 <RCCEx_GetSAICLKFreq+0x114>
34186734:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186738:	4298      	cmp	r0, r3
3418673a:	d140      	bne.n	341867be <RCCEx_GetSAICLKFreq+0xfa>
3418673c:	483c      	ldr	r0, [pc, #240]	@ (34186830 <RCCEx_GetSAICLKFreq+0x16c>)
3418673e:	bd10      	pop	{r4, pc}
34186740:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186744:	4298      	cmp	r0, r3
34186746:	d04b      	beq.n	341867e0 <RCCEx_GetSAICLKFreq+0x11c>
34186748:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418674c:	4298      	cmp	r0, r3
3418674e:	d047      	beq.n	341867e0 <RCCEx_GetSAICLKFreq+0x11c>
34186750:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186754:	4298      	cmp	r0, r3
34186756:	d132      	bne.n	341867be <RCCEx_GetSAICLKFreq+0xfa>
34186758:	4b30      	ldr	r3, [pc, #192]	@ (3418681c <RCCEx_GetSAICLKFreq+0x158>)
3418675a:	6858      	ldr	r0, [r3, #4]
3418675c:	f010 0004 	ands.w	r0, r0, #4
34186760:	d0dc      	beq.n	3418671c <RCCEx_GetSAICLKFreq+0x58>
34186762:	4834      	ldr	r0, [pc, #208]	@ (34186834 <RCCEx_GetSAICLKFreq+0x170>)
34186764:	bd10      	pop	{r4, pc}
34186766:	4b34      	ldr	r3, [pc, #208]	@ (34186838 <RCCEx_GetSAICLKFreq+0x174>)
34186768:	4298      	cmp	r0, r3
3418676a:	d128      	bne.n	341867be <RCCEx_GetSAICLKFreq+0xfa>
3418676c:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186770:	f7ff b9c6 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186774:	4b31      	ldr	r3, [pc, #196]	@ (3418683c <RCCEx_GetSAICLKFreq+0x178>)
34186776:	4298      	cmp	r0, r3
34186778:	d023      	beq.n	341867c2 <RCCEx_GetSAICLKFreq+0xfe>
3418677a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418677e:	4298      	cmp	r0, r3
34186780:	d01f      	beq.n	341867c2 <RCCEx_GetSAICLKFreq+0xfe>
34186782:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186786:	4298      	cmp	r0, r3
34186788:	d119      	bne.n	341867be <RCCEx_GetSAICLKFreq+0xfa>
3418678a:	4b24      	ldr	r3, [pc, #144]	@ (3418681c <RCCEx_GetSAICLKFreq+0x158>)
3418678c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186790:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34186794:	d0c2      	beq.n	3418671c <RCCEx_GetSAICLKFreq+0x58>
34186796:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
3418679a:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
3418679e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341867a2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341867a6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341867aa:	f100 0401 	add.w	r4, r0, #1
341867ae:	d02f      	beq.n	34186810 <RCCEx_GetSAICLKFreq+0x14c>
341867b0:	d826      	bhi.n	34186800 <RCCEx_GetSAICLKFreq+0x13c>
341867b2:	b303      	cbz	r3, 341867f6 <RCCEx_GetSAICLKFreq+0x132>
341867b4:	f7fe ff76 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
341867b8:	fbb0 f0f4 	udiv	r0, r0, r4
341867bc:	bd10      	pop	{r4, pc}
341867be:	2000      	movs	r0, #0
341867c0:	bd10      	pop	{r4, pc}
341867c2:	4b16      	ldr	r3, [pc, #88]	@ (3418681c <RCCEx_GetSAICLKFreq+0x158>)
341867c4:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341867c8:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
341867cc:	d0a6      	beq.n	3418671c <RCCEx_GetSAICLKFreq+0x58>
341867ce:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
341867d2:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
341867d6:	e7e2      	b.n	3418679e <RCCEx_GetSAICLKFreq+0xda>
341867d8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341867dc:	f7ff ba20 	b.w	34185c20 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
341867e0:	4b0e      	ldr	r3, [pc, #56]	@ (3418681c <RCCEx_GetSAICLKFreq+0x158>)
341867e2:	6858      	ldr	r0, [r3, #4]
341867e4:	f010 0008 	ands.w	r0, r0, #8
341867e8:	d098      	beq.n	3418671c <RCCEx_GetSAICLKFreq+0x58>
341867ea:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341867ec:	4814      	ldr	r0, [pc, #80]	@ (34186840 <RCCEx_GetSAICLKFreq+0x17c>)
341867ee:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341867f2:	40d8      	lsrs	r0, r3
341867f4:	bd10      	pop	{r4, pc}
341867f6:	f7fe fe9b 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
341867fa:	fbb0 f0f4 	udiv	r0, r0, r4
341867fe:	bd10      	pop	{r4, pc}
34186800:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186804:	d1db      	bne.n	341867be <RCCEx_GetSAICLKFreq+0xfa>
34186806:	f7ff f8c1 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
3418680a:	fbb0 f0f4 	udiv	r0, r0, r4
3418680e:	bd10      	pop	{r4, pc}
34186810:	f7ff f802 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34186814:	fbb0 f0f4 	udiv	r0, r0, r4
34186818:	bd10      	pop	{r4, pc}
3418681a:	bf00      	nop
3418681c:	56028000 	.word	0x56028000
34186820:	07041418 	.word	0x07041418
34186824:	07021418 	.word	0x07021418
34186828:	07061418 	.word	0x07061418
3418682c:	07071418 	.word	0x07071418
34186830:	00bb8000 	.word	0x00bb8000
34186834:	003d0900 	.word	0x003d0900
34186838:	07011818 	.word	0x07011818
3418683c:	07031418 	.word	0x07031418
34186840:	03d09000 	.word	0x03d09000

34186844 <RCCEx_GetI3CCLKFreq>:
34186844:	b538      	push	{r3, r4, r5, lr}
34186846:	2307      	movs	r3, #7
34186848:	4a46      	ldr	r2, [pc, #280]	@ (34186964 <RCCEx_GetI3CCLKFreq+0x120>)
3418684a:	f3c0 2104 	ubfx	r1, r0, #8, #5
3418684e:	f8d2 5150 	ldr.w	r5, [r2, #336]	@ 0x150
34186852:	408b      	lsls	r3, r1
34186854:	402b      	ands	r3, r5
34186856:	4c44      	ldr	r4, [pc, #272]	@ (34186968 <RCCEx_GetI3CCLKFreq+0x124>)
34186858:	40cb      	lsrs	r3, r1
3418685a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418685e:	42a0      	cmp	r0, r4
34186860:	d062      	beq.n	34186928 <RCCEx_GetI3CCLKFreq+0xe4>
34186862:	d81b      	bhi.n	3418689c <RCCEx_GetI3CCLKFreq+0x58>
34186864:	4b41      	ldr	r3, [pc, #260]	@ (3418696c <RCCEx_GetI3CCLKFreq+0x128>)
34186866:	4298      	cmp	r0, r3
34186868:	d05a      	beq.n	34186920 <RCCEx_GetI3CCLKFreq+0xdc>
3418686a:	d831      	bhi.n	341868d0 <RCCEx_GetI3CCLKFreq+0x8c>
3418686c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186870:	4298      	cmp	r0, r3
34186872:	d007      	beq.n	34186884 <RCCEx_GetI3CCLKFreq+0x40>
34186874:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
34186878:	4298      	cmp	r0, r3
3418687a:	d051      	beq.n	34186920 <RCCEx_GetI3CCLKFreq+0xdc>
3418687c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186880:	4298      	cmp	r0, r3
34186882:	d114      	bne.n	341868ae <RCCEx_GetI3CCLKFreq+0x6a>
34186884:	f7fc fdd0 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34186888:	4b36      	ldr	r3, [pc, #216]	@ (34186964 <RCCEx_GetI3CCLKFreq+0x120>)
3418688a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418688c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418688e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186892:	f003 0307 	and.w	r3, r3, #7
34186896:	40d0      	lsrs	r0, r2
34186898:	40d8      	lsrs	r0, r3
3418689a:	bd38      	pop	{r3, r4, r5, pc}
3418689c:	4b34      	ldr	r3, [pc, #208]	@ (34186970 <RCCEx_GetI3CCLKFreq+0x12c>)
3418689e:	4298      	cmp	r0, r3
341868a0:	d00f      	beq.n	341868c2 <RCCEx_GetI3CCLKFreq+0x7e>
341868a2:	d906      	bls.n	341868b2 <RCCEx_GetI3CCLKFreq+0x6e>
341868a4:	4b33      	ldr	r3, [pc, #204]	@ (34186974 <RCCEx_GetI3CCLKFreq+0x130>)
341868a6:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341868aa:	4298      	cmp	r0, r3
341868ac:	d02e      	beq.n	3418690c <RCCEx_GetI3CCLKFreq+0xc8>
341868ae:	2000      	movs	r0, #0
341868b0:	bd38      	pop	{r3, r4, r5, pc}
341868b2:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341868b6:	4298      	cmp	r0, r3
341868b8:	d036      	beq.n	34186928 <RCCEx_GetI3CCLKFreq+0xe4>
341868ba:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
341868be:	4298      	cmp	r0, r3
341868c0:	d1f5      	bne.n	341868ae <RCCEx_GetI3CCLKFreq+0x6a>
341868c2:	4b28      	ldr	r3, [pc, #160]	@ (34186964 <RCCEx_GetI3CCLKFreq+0x120>)
341868c4:	6858      	ldr	r0, [r3, #4]
341868c6:	f010 0004 	ands.w	r0, r0, #4
341868ca:	bf18      	it	ne
341868cc:	482a      	ldrne	r0, [pc, #168]	@ (34186978 <RCCEx_GetI3CCLKFreq+0x134>)
341868ce:	bd38      	pop	{r3, r4, r5, pc}
341868d0:	4b2a      	ldr	r3, [pc, #168]	@ (3418697c <RCCEx_GetI3CCLKFreq+0x138>)
341868d2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341868d6:	4298      	cmp	r0, r3
341868d8:	d1e9      	bne.n	341868ae <RCCEx_GetI3CCLKFreq+0x6a>
341868da:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
341868de:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
341868e2:	d0da      	beq.n	3418689a <RCCEx_GetI3CCLKFreq+0x56>
341868e4:	f8d2 00e8 	ldr.w	r0, [r2, #232]	@ 0xe8
341868e8:	f8d2 30e8 	ldr.w	r3, [r2, #232]	@ 0xe8
341868ec:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341868f0:	f3c0 4007 	ubfx	r0, r0, #16, #8
341868f4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341868f8:	f100 0401 	add.w	r4, r0, #1
341868fc:	d02c      	beq.n	34186958 <RCCEx_GetI3CCLKFreq+0x114>
341868fe:	d823      	bhi.n	34186948 <RCCEx_GetI3CCLKFreq+0x104>
34186900:	b1eb      	cbz	r3, 3418693e <RCCEx_GetI3CCLKFreq+0xfa>
34186902:	f7fe fecf 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34186906:	fbb0 f0f4 	udiv	r0, r0, r4
3418690a:	bd38      	pop	{r3, r4, r5, pc}
3418690c:	6850      	ldr	r0, [r2, #4]
3418690e:	f010 0008 	ands.w	r0, r0, #8
34186912:	d0c2      	beq.n	3418689a <RCCEx_GetI3CCLKFreq+0x56>
34186914:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186916:	481a      	ldr	r0, [pc, #104]	@ (34186980 <RCCEx_GetI3CCLKFreq+0x13c>)
34186918:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418691c:	40d8      	lsrs	r0, r3
3418691e:	bd38      	pop	{r3, r4, r5, pc}
34186920:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186924:	f7ff b8ec 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186928:	4b0e      	ldr	r3, [pc, #56]	@ (34186964 <RCCEx_GetI3CCLKFreq+0x120>)
3418692a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418692e:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186932:	d0b2      	beq.n	3418689a <RCCEx_GetI3CCLKFreq+0x56>
34186934:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186938:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
3418693c:	e7d6      	b.n	341868ec <RCCEx_GetI3CCLKFreq+0xa8>
3418693e:	f7fe fdf7 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34186942:	fbb0 f0f4 	udiv	r0, r0, r4
34186946:	bd38      	pop	{r3, r4, r5, pc}
34186948:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418694c:	d1af      	bne.n	341868ae <RCCEx_GetI3CCLKFreq+0x6a>
3418694e:	f7ff f81d 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34186952:	fbb0 f0f4 	udiv	r0, r0, r4
34186956:	bd38      	pop	{r3, r4, r5, pc}
34186958:	f7fe ff5e 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
3418695c:	fbb0 f0f4 	udiv	r0, r0, r4
34186960:	bd38      	pop	{r3, r4, r5, pc}
34186962:	bf00      	nop
34186964:	56028000 	.word	0x56028000
34186968:	0703100c 	.word	0x0703100c
3418696c:	0701140c 	.word	0x0701140c
34186970:	0704140c 	.word	0x0704140c
34186974:	0705100c 	.word	0x0705100c
34186978:	003d0900 	.word	0x003d0900
3418697c:	0702100c 	.word	0x0702100c
34186980:	03d09000 	.word	0x03d09000

34186984 <RCCEx_GetSDMMCCLKFreq>:
34186984:	b538      	push	{r3, r4, r5, lr}
34186986:	2303      	movs	r3, #3
34186988:	4c33      	ldr	r4, [pc, #204]	@ (34186a58 <RCCEx_GetSDMMCCLKFreq+0xd4>)
3418698a:	f3c0 2204 	ubfx	r2, r0, #8, #5
3418698e:	f8d4 5160 	ldr.w	r5, [r4, #352]	@ 0x160
34186992:	4093      	lsls	r3, r2
34186994:	402b      	ands	r3, r5
34186996:	4931      	ldr	r1, [pc, #196]	@ (34186a5c <RCCEx_GetSDMMCCLKFreq+0xd8>)
34186998:	40d3      	lsrs	r3, r2
3418699a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418699e:	4288      	cmp	r0, r1
341869a0:	d015      	beq.n	341869ce <RCCEx_GetSDMMCCLKFreq+0x4a>
341869a2:	d80b      	bhi.n	341869bc <RCCEx_GetSDMMCCLKFreq+0x38>
341869a4:	4b2e      	ldr	r3, [pc, #184]	@ (34186a60 <RCCEx_GetSDMMCCLKFreq+0xdc>)
341869a6:	4298      	cmp	r0, r3
341869a8:	d026      	beq.n	341869f8 <RCCEx_GetSDMMCCLKFreq+0x74>
341869aa:	d822      	bhi.n	341869f2 <RCCEx_GetSDMMCCLKFreq+0x6e>
341869ac:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341869b0:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341869b4:	4298      	cmp	r0, r3
341869b6:	d015      	beq.n	341869e4 <RCCEx_GetSDMMCCLKFreq+0x60>
341869b8:	2000      	movs	r0, #0
341869ba:	bd38      	pop	{r3, r4, r5, pc}
341869bc:	4b29      	ldr	r3, [pc, #164]	@ (34186a64 <RCCEx_GetSDMMCCLKFreq+0xe0>)
341869be:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341869c2:	429a      	cmp	r2, r3
341869c4:	d01c      	beq.n	34186a00 <RCCEx_GetSDMMCCLKFreq+0x7c>
341869c6:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
341869ca:	4298      	cmp	r0, r3
341869cc:	d1f4      	bne.n	341869b8 <RCCEx_GetSDMMCCLKFreq+0x34>
341869ce:	4b22      	ldr	r3, [pc, #136]	@ (34186a58 <RCCEx_GetSDMMCCLKFreq+0xd4>)
341869d0:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341869d4:	f010 0008 	ands.w	r0, r0, #8
341869d8:	d0ef      	beq.n	341869ba <RCCEx_GetSDMMCCLKFreq+0x36>
341869da:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
341869de:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
341869e2:	e016      	b.n	34186a12 <RCCEx_GetSDMMCCLKFreq+0x8e>
341869e4:	f7fc fd20 	bl	34183428 <HAL_RCC_GetSysClockFreq>
341869e8:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341869ea:	f3c3 5302 	ubfx	r3, r3, #20, #3
341869ee:	40d8      	lsrs	r0, r3
341869f0:	bd38      	pop	{r3, r4, r5, pc}
341869f2:	4b1d      	ldr	r3, [pc, #116]	@ (34186a68 <RCCEx_GetSDMMCCLKFreq+0xe4>)
341869f4:	4298      	cmp	r0, r3
341869f6:	d1df      	bne.n	341869b8 <RCCEx_GetSDMMCCLKFreq+0x34>
341869f8:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
341869fc:	f7ff b880 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186a00:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186a04:	f010 0010 	ands.w	r0, r0, #16
34186a08:	d0d7      	beq.n	341869ba <RCCEx_GetSDMMCCLKFreq+0x36>
34186a0a:	f8d4 00d4 	ldr.w	r0, [r4, #212]	@ 0xd4
34186a0e:	f8d4 30d4 	ldr.w	r3, [r4, #212]	@ 0xd4
34186a12:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186a16:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186a1a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186a1e:	f100 0401 	add.w	r4, r0, #1
34186a22:	d013      	beq.n	34186a4c <RCCEx_GetSDMMCCLKFreq+0xc8>
34186a24:	d805      	bhi.n	34186a32 <RCCEx_GetSDMMCCLKFreq+0xae>
34186a26:	b163      	cbz	r3, 34186a42 <RCCEx_GetSDMMCCLKFreq+0xbe>
34186a28:	f7fe fe3c 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34186a2c:	fbb0 f0f4 	udiv	r0, r0, r4
34186a30:	bd38      	pop	{r3, r4, r5, pc}
34186a32:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186a36:	d1bf      	bne.n	341869b8 <RCCEx_GetSDMMCCLKFreq+0x34>
34186a38:	f7fe ffa8 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34186a3c:	fbb0 f0f4 	udiv	r0, r0, r4
34186a40:	bd38      	pop	{r3, r4, r5, pc}
34186a42:	f7fe fd75 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34186a46:	fbb0 f0f4 	udiv	r0, r0, r4
34186a4a:	bd38      	pop	{r3, r4, r5, pc}
34186a4c:	f7fe fee4 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34186a50:	fbb0 f0f4 	udiv	r0, r0, r4
34186a54:	bd38      	pop	{r3, r4, r5, pc}
34186a56:	bf00      	nop
34186a58:	56028000 	.word	0x56028000
34186a5c:	0302001c 	.word	0x0302001c
34186a60:	0301001c 	.word	0x0301001c
34186a64:	0303001c 	.word	0x0303001c
34186a68:	0301041c 	.word	0x0301041c

34186a6c <RCCEx_GetI2CCLKFreq>:
34186a6c:	2307      	movs	r3, #7
34186a6e:	4a5f      	ldr	r2, [pc, #380]	@ (34186bec <RCCEx_GetI2CCLKFreq+0x180>)
34186a70:	b510      	push	{r4, lr}
34186a72:	f8d2 4150 	ldr.w	r4, [r2, #336]	@ 0x150
34186a76:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186a7a:	4093      	lsls	r3, r2
34186a7c:	4023      	ands	r3, r4
34186a7e:	495c      	ldr	r1, [pc, #368]	@ (34186bf0 <RCCEx_GetI2CCLKFreq+0x184>)
34186a80:	40d3      	lsrs	r3, r2
34186a82:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186a86:	4288      	cmp	r0, r1
34186a88:	d026      	beq.n	34186ad8 <RCCEx_GetI2CCLKFreq+0x6c>
34186a8a:	d814      	bhi.n	34186ab6 <RCCEx_GetI2CCLKFreq+0x4a>
34186a8c:	4b59      	ldr	r3, [pc, #356]	@ (34186bf4 <RCCEx_GetI2CCLKFreq+0x188>)
34186a8e:	4298      	cmp	r0, r3
34186a90:	d06f      	beq.n	34186b72 <RCCEx_GetI2CCLKFreq+0x106>
34186a92:	d843      	bhi.n	34186b1c <RCCEx_GetI2CCLKFreq+0xb0>
34186a94:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186a98:	4298      	cmp	r0, r3
34186a9a:	d07a      	beq.n	34186b92 <RCCEx_GetI2CCLKFreq+0x126>
34186a9c:	d864      	bhi.n	34186b68 <RCCEx_GetI2CCLKFreq+0xfc>
34186a9e:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186aa2:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186aa6:	429a      	cmp	r2, r3
34186aa8:	d073      	beq.n	34186b92 <RCCEx_GetI2CCLKFreq+0x126>
34186aaa:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186aae:	4298      	cmp	r0, r3
34186ab0:	d06f      	beq.n	34186b92 <RCCEx_GetI2CCLKFreq+0x126>
34186ab2:	2000      	movs	r0, #0
34186ab4:	bd10      	pop	{r4, pc}
34186ab6:	4b50      	ldr	r3, [pc, #320]	@ (34186bf8 <RCCEx_GetI2CCLKFreq+0x18c>)
34186ab8:	4298      	cmp	r0, r3
34186aba:	d063      	beq.n	34186b84 <RCCEx_GetI2CCLKFreq+0x118>
34186abc:	d817      	bhi.n	34186aee <RCCEx_GetI2CCLKFreq+0x82>
34186abe:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186ac2:	4298      	cmp	r0, r3
34186ac4:	d008      	beq.n	34186ad8 <RCCEx_GetI2CCLKFreq+0x6c>
34186ac6:	d858      	bhi.n	34186b7a <RCCEx_GetI2CCLKFreq+0x10e>
34186ac8:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186acc:	4298      	cmp	r0, r3
34186ace:	d003      	beq.n	34186ad8 <RCCEx_GetI2CCLKFreq+0x6c>
34186ad0:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186ad4:	4298      	cmp	r0, r3
34186ad6:	d1ec      	bne.n	34186ab2 <RCCEx_GetI2CCLKFreq+0x46>
34186ad8:	4b44      	ldr	r3, [pc, #272]	@ (34186bec <RCCEx_GetI2CCLKFreq+0x180>)
34186ada:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186ade:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186ae2:	d0e7      	beq.n	34186ab4 <RCCEx_GetI2CCLKFreq+0x48>
34186ae4:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186ae8:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186aec:	e02c      	b.n	34186b48 <RCCEx_GetI2CCLKFreq+0xdc>
34186aee:	4b43      	ldr	r3, [pc, #268]	@ (34186bfc <RCCEx_GetI2CCLKFreq+0x190>)
34186af0:	4298      	cmp	r0, r3
34186af2:	d008      	beq.n	34186b06 <RCCEx_GetI2CCLKFreq+0x9a>
34186af4:	d859      	bhi.n	34186baa <RCCEx_GetI2CCLKFreq+0x13e>
34186af6:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186afa:	4298      	cmp	r0, r3
34186afc:	d042      	beq.n	34186b84 <RCCEx_GetI2CCLKFreq+0x118>
34186afe:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
34186b02:	4298      	cmp	r0, r3
34186b04:	d1d5      	bne.n	34186ab2 <RCCEx_GetI2CCLKFreq+0x46>
34186b06:	4b39      	ldr	r3, [pc, #228]	@ (34186bec <RCCEx_GetI2CCLKFreq+0x180>)
34186b08:	6858      	ldr	r0, [r3, #4]
34186b0a:	f010 0008 	ands.w	r0, r0, #8
34186b0e:	d0d1      	beq.n	34186ab4 <RCCEx_GetI2CCLKFreq+0x48>
34186b10:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34186b12:	483b      	ldr	r0, [pc, #236]	@ (34186c00 <RCCEx_GetI2CCLKFreq+0x194>)
34186b14:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186b18:	40d8      	lsrs	r0, r3
34186b1a:	bd10      	pop	{r4, pc}
34186b1c:	4b39      	ldr	r3, [pc, #228]	@ (34186c04 <RCCEx_GetI2CCLKFreq+0x198>)
34186b1e:	4298      	cmp	r0, r3
34186b20:	d008      	beq.n	34186b34 <RCCEx_GetI2CCLKFreq+0xc8>
34186b22:	d849      	bhi.n	34186bb8 <RCCEx_GetI2CCLKFreq+0x14c>
34186b24:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186b28:	4298      	cmp	r0, r3
34186b2a:	d022      	beq.n	34186b72 <RCCEx_GetI2CCLKFreq+0x106>
34186b2c:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
34186b30:	4298      	cmp	r0, r3
34186b32:	d1be      	bne.n	34186ab2 <RCCEx_GetI2CCLKFreq+0x46>
34186b34:	4b2d      	ldr	r3, [pc, #180]	@ (34186bec <RCCEx_GetI2CCLKFreq+0x180>)
34186b36:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186b3a:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34186b3e:	d0b9      	beq.n	34186ab4 <RCCEx_GetI2CCLKFreq+0x48>
34186b40:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34186b44:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
34186b48:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186b4c:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186b50:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186b54:	f100 0401 	add.w	r4, r0, #1
34186b58:	d043      	beq.n	34186be2 <RCCEx_GetI2CCLKFreq+0x176>
34186b5a:	d839      	bhi.n	34186bd0 <RCCEx_GetI2CCLKFreq+0x164>
34186b5c:	b39b      	cbz	r3, 34186bc6 <RCCEx_GetI2CCLKFreq+0x15a>
34186b5e:	f7fe fda1 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34186b62:	fbb0 f0f4 	udiv	r0, r0, r4
34186b66:	bd10      	pop	{r4, pc}
34186b68:	4b27      	ldr	r3, [pc, #156]	@ (34186c08 <RCCEx_GetI2CCLKFreq+0x19c>)
34186b6a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186b6e:	4298      	cmp	r0, r3
34186b70:	d19f      	bne.n	34186ab2 <RCCEx_GetI2CCLKFreq+0x46>
34186b72:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186b76:	f7fe bfc3 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186b7a:	4b24      	ldr	r3, [pc, #144]	@ (34186c0c <RCCEx_GetI2CCLKFreq+0x1a0>)
34186b7c:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186b80:	4298      	cmp	r0, r3
34186b82:	d196      	bne.n	34186ab2 <RCCEx_GetI2CCLKFreq+0x46>
34186b84:	4b19      	ldr	r3, [pc, #100]	@ (34186bec <RCCEx_GetI2CCLKFreq+0x180>)
34186b86:	6858      	ldr	r0, [r3, #4]
34186b88:	f010 0004 	ands.w	r0, r0, #4
34186b8c:	bf18      	it	ne
34186b8e:	4820      	ldrne	r0, [pc, #128]	@ (34186c10 <RCCEx_GetI2CCLKFreq+0x1a4>)
34186b90:	bd10      	pop	{r4, pc}
34186b92:	f7fc fc49 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34186b96:	4b15      	ldr	r3, [pc, #84]	@ (34186bec <RCCEx_GetI2CCLKFreq+0x180>)
34186b98:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186b9a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186b9c:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186ba0:	f003 0307 	and.w	r3, r3, #7
34186ba4:	40d0      	lsrs	r0, r2
34186ba6:	40d8      	lsrs	r0, r3
34186ba8:	bd10      	pop	{r4, pc}
34186baa:	4b1a      	ldr	r3, [pc, #104]	@ (34186c14 <RCCEx_GetI2CCLKFreq+0x1a8>)
34186bac:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186bb0:	4298      	cmp	r0, r3
34186bb2:	f47f af7e 	bne.w	34186ab2 <RCCEx_GetI2CCLKFreq+0x46>
34186bb6:	e7a6      	b.n	34186b06 <RCCEx_GetI2CCLKFreq+0x9a>
34186bb8:	4b17      	ldr	r3, [pc, #92]	@ (34186c18 <RCCEx_GetI2CCLKFreq+0x1ac>)
34186bba:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186bbe:	4298      	cmp	r0, r3
34186bc0:	f47f af77 	bne.w	34186ab2 <RCCEx_GetI2CCLKFreq+0x46>
34186bc4:	e7b6      	b.n	34186b34 <RCCEx_GetI2CCLKFreq+0xc8>
34186bc6:	f7fe fcb3 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34186bca:	fbb0 f0f4 	udiv	r0, r0, r4
34186bce:	bd10      	pop	{r4, pc}
34186bd0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186bd4:	f47f af6d 	bne.w	34186ab2 <RCCEx_GetI2CCLKFreq+0x46>
34186bd8:	f7fe fed8 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34186bdc:	fbb0 f0f4 	udiv	r0, r0, r4
34186be0:	bd10      	pop	{r4, pc}
34186be2:	f7fe fe19 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34186be6:	fbb0 f0f4 	udiv	r0, r0, r4
34186bea:	bd10      	pop	{r4, pc}
34186bec:	56028000 	.word	0x56028000
34186bf0:	0703000c 	.word	0x0703000c
34186bf4:	0701080c 	.word	0x0701080c
34186bf8:	0704080c 	.word	0x0704080c
34186bfc:	0705040c 	.word	0x0705040c
34186c00:	03d09000 	.word	0x03d09000
34186c04:	0702040c 	.word	0x0702040c
34186c08:	0701000c 	.word	0x0701000c
34186c0c:	0704000c 	.word	0x0704000c
34186c10:	003d0900 	.word	0x003d0900
34186c14:	0705080c 	.word	0x0705080c
34186c18:	0702080c 	.word	0x0702080c

34186c1c <RCCEx_GetLPTIMCLKFreq>:
34186c1c:	b538      	push	{r3, r4, r5, lr}
34186c1e:	2307      	movs	r3, #7
34186c20:	4c73      	ldr	r4, [pc, #460]	@ (34186df0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186c22:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186c26:	f8d4 5170 	ldr.w	r5, [r4, #368]	@ 0x170
34186c2a:	4093      	lsls	r3, r2
34186c2c:	402b      	ands	r3, r5
34186c2e:	4971      	ldr	r1, [pc, #452]	@ (34186df4 <RCCEx_GetLPTIMCLKFreq+0x1d8>)
34186c30:	40d3      	lsrs	r3, r2
34186c32:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186c36:	4288      	cmp	r0, r1
34186c38:	d02e      	beq.n	34186c98 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186c3a:	d812      	bhi.n	34186c62 <RCCEx_GetLPTIMCLKFreq+0x46>
34186c3c:	4b6e      	ldr	r3, [pc, #440]	@ (34186df8 <RCCEx_GetLPTIMCLKFreq+0x1dc>)
34186c3e:	4298      	cmp	r0, r3
34186c40:	d076      	beq.n	34186d30 <RCCEx_GetLPTIMCLKFreq+0x114>
34186c42:	d846      	bhi.n	34186cd2 <RCCEx_GetLPTIMCLKFreq+0xb6>
34186c44:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186c48:	4298      	cmp	r0, r3
34186c4a:	d17d      	bne.n	34186d48 <RCCEx_GetLPTIMCLKFreq+0x12c>
34186c4c:	f7fc fbec 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34186c50:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186c52:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186c54:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186c58:	40d0      	lsrs	r0, r2
34186c5a:	f003 0307 	and.w	r3, r3, #7
34186c5e:	40d8      	lsrs	r0, r3
34186c60:	bd38      	pop	{r3, r4, r5, pc}
34186c62:	4b66      	ldr	r3, [pc, #408]	@ (34186dfc <RCCEx_GetLPTIMCLKFreq+0x1e0>)
34186c64:	4298      	cmp	r0, r3
34186c66:	f000 809a 	beq.w	34186d9e <RCCEx_GetLPTIMCLKFreq+0x182>
34186c6a:	d846      	bhi.n	34186cfa <RCCEx_GetLPTIMCLKFreq+0xde>
34186c6c:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186c70:	4298      	cmp	r0, r3
34186c72:	f000 808e 	beq.w	34186d92 <RCCEx_GetLPTIMCLKFreq+0x176>
34186c76:	f200 8081 	bhi.w	34186d7c <RCCEx_GetLPTIMCLKFreq+0x160>
34186c7a:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186c7e:	4298      	cmp	r0, r3
34186c80:	f000 8087 	beq.w	34186d92 <RCCEx_GetLPTIMCLKFreq+0x176>
34186c84:	f200 809c 	bhi.w	34186dc0 <RCCEx_GetLPTIMCLKFreq+0x1a4>
34186c88:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186c8c:	4298      	cmp	r0, r3
34186c8e:	d003      	beq.n	34186c98 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186c90:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186c94:	4298      	cmp	r0, r3
34186c96:	d13f      	bne.n	34186d18 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186c98:	4b55      	ldr	r3, [pc, #340]	@ (34186df0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186c9a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186c9e:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186ca2:	d0dd      	beq.n	34186c60 <RCCEx_GetLPTIMCLKFreq+0x44>
34186ca4:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186ca8:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186cac:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186cb0:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186cb4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186cb8:	f100 0401 	add.w	r4, r0, #1
34186cbc:	f000 8092 	beq.w	34186de4 <RCCEx_GetLPTIMCLKFreq+0x1c8>
34186cc0:	d876      	bhi.n	34186db0 <RCCEx_GetLPTIMCLKFreq+0x194>
34186cc2:	2b00      	cmp	r3, #0
34186cc4:	f000 8089 	beq.w	34186dda <RCCEx_GetLPTIMCLKFreq+0x1be>
34186cc8:	f7fe fcec 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34186ccc:	fbb0 f0f4 	udiv	r0, r0, r4
34186cd0:	bd38      	pop	{r3, r4, r5, pc}
34186cd2:	4b4b      	ldr	r3, [pc, #300]	@ (34186e00 <RCCEx_GetLPTIMCLKFreq+0x1e4>)
34186cd4:	4298      	cmp	r0, r3
34186cd6:	d00c      	beq.n	34186cf2 <RCCEx_GetLPTIMCLKFreq+0xd6>
34186cd8:	d920      	bls.n	34186d1c <RCCEx_GetLPTIMCLKFreq+0x100>
34186cda:	4b4a      	ldr	r3, [pc, #296]	@ (34186e04 <RCCEx_GetLPTIMCLKFreq+0x1e8>)
34186cdc:	4298      	cmp	r0, r3
34186cde:	d0db      	beq.n	34186c98 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186ce0:	d872      	bhi.n	34186dc8 <RCCEx_GetLPTIMCLKFreq+0x1ac>
34186ce2:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186ce6:	4298      	cmp	r0, r3
34186ce8:	d003      	beq.n	34186cf2 <RCCEx_GetLPTIMCLKFreq+0xd6>
34186cea:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186cee:	4298      	cmp	r0, r3
34186cf0:	d112      	bne.n	34186d18 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186cf2:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186cf6:	f7fe bf03 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186cfa:	4b43      	ldr	r3, [pc, #268]	@ (34186e08 <RCCEx_GetLPTIMCLKFreq+0x1ec>)
34186cfc:	4298      	cmp	r0, r3
34186cfe:	d035      	beq.n	34186d6c <RCCEx_GetLPTIMCLKFreq+0x150>
34186d00:	d82b      	bhi.n	34186d5a <RCCEx_GetLPTIMCLKFreq+0x13e>
34186d02:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186d06:	4298      	cmp	r0, r3
34186d08:	d049      	beq.n	34186d9e <RCCEx_GetLPTIMCLKFreq+0x182>
34186d0a:	d862      	bhi.n	34186dd2 <RCCEx_GetLPTIMCLKFreq+0x1b6>
34186d0c:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186d10:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186d14:	4298      	cmp	r0, r3
34186d16:	d042      	beq.n	34186d9e <RCCEx_GetLPTIMCLKFreq+0x182>
34186d18:	2000      	movs	r0, #0
34186d1a:	bd38      	pop	{r3, r4, r5, pc}
34186d1c:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186d20:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186d24:	429a      	cmp	r2, r3
34186d26:	d0e4      	beq.n	34186cf2 <RCCEx_GetLPTIMCLKFreq+0xd6>
34186d28:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34186d2c:	4298      	cmp	r0, r3
34186d2e:	d1f3      	bne.n	34186d18 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186d30:	f7fc fb7a 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34186d34:	4b2e      	ldr	r3, [pc, #184]	@ (34186df0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186d36:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186d38:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186d3a:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186d3e:	f3c3 3302 	ubfx	r3, r3, #12, #3
34186d42:	40d0      	lsrs	r0, r2
34186d44:	40d8      	lsrs	r0, r3
34186d46:	bd38      	pop	{r3, r4, r5, pc}
34186d48:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186d4c:	4298      	cmp	r0, r3
34186d4e:	d0ef      	beq.n	34186d30 <RCCEx_GetLPTIMCLKFreq+0x114>
34186d50:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186d54:	4298      	cmp	r0, r3
34186d56:	d0eb      	beq.n	34186d30 <RCCEx_GetLPTIMCLKFreq+0x114>
34186d58:	e7de      	b.n	34186d18 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186d5a:	4b2c      	ldr	r3, [pc, #176]	@ (34186e0c <RCCEx_GetLPTIMCLKFreq+0x1f0>)
34186d5c:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186d60:	429a      	cmp	r2, r3
34186d62:	d003      	beq.n	34186d6c <RCCEx_GetLPTIMCLKFreq+0x150>
34186d64:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186d68:	4298      	cmp	r0, r3
34186d6a:	d1d5      	bne.n	34186d18 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186d6c:	f7fc fb5c 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34186d70:	4b1f      	ldr	r3, [pc, #124]	@ (34186df0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186d72:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186d74:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186d78:	40d8      	lsrs	r0, r3
34186d7a:	bd38      	pop	{r3, r4, r5, pc}
34186d7c:	4b24      	ldr	r3, [pc, #144]	@ (34186e10 <RCCEx_GetLPTIMCLKFreq+0x1f4>)
34186d7e:	4298      	cmp	r0, r3
34186d80:	d007      	beq.n	34186d92 <RCCEx_GetLPTIMCLKFreq+0x176>
34186d82:	f503 4370 	add.w	r3, r3, #61440	@ 0xf000
34186d86:	4298      	cmp	r0, r3
34186d88:	d009      	beq.n	34186d9e <RCCEx_GetLPTIMCLKFreq+0x182>
34186d8a:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186d8e:	4298      	cmp	r0, r3
34186d90:	d1c2      	bne.n	34186d18 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186d92:	4b17      	ldr	r3, [pc, #92]	@ (34186df0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186d94:	6858      	ldr	r0, [r3, #4]
34186d96:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186d9a:	03c0      	lsls	r0, r0, #15
34186d9c:	bd38      	pop	{r3, r4, r5, pc}
34186d9e:	4b14      	ldr	r3, [pc, #80]	@ (34186df0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186da0:	685b      	ldr	r3, [r3, #4]
34186da2:	f013 0f01 	tst.w	r3, #1
34186da6:	bf14      	ite	ne
34186da8:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
34186dac:	2000      	moveq	r0, #0
34186dae:	bd38      	pop	{r3, r4, r5, pc}
34186db0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186db4:	d1b0      	bne.n	34186d18 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186db6:	f7fe fde9 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34186dba:	fbb0 f0f4 	udiv	r0, r0, r4
34186dbe:	bd38      	pop	{r3, r4, r5, pc}
34186dc0:	4b14      	ldr	r3, [pc, #80]	@ (34186e14 <RCCEx_GetLPTIMCLKFreq+0x1f8>)
34186dc2:	4298      	cmp	r0, r3
34186dc4:	d0e5      	beq.n	34186d92 <RCCEx_GetLPTIMCLKFreq+0x176>
34186dc6:	e7a7      	b.n	34186d18 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186dc8:	4b13      	ldr	r3, [pc, #76]	@ (34186e18 <RCCEx_GetLPTIMCLKFreq+0x1fc>)
34186dca:	4298      	cmp	r0, r3
34186dcc:	f43f af64 	beq.w	34186c98 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186dd0:	e7a2      	b.n	34186d18 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186dd2:	4b12      	ldr	r3, [pc, #72]	@ (34186e1c <RCCEx_GetLPTIMCLKFreq+0x200>)
34186dd4:	4298      	cmp	r0, r3
34186dd6:	d0c9      	beq.n	34186d6c <RCCEx_GetLPTIMCLKFreq+0x150>
34186dd8:	e79e      	b.n	34186d18 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186dda:	f7fe fba9 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34186dde:	fbb0 f0f4 	udiv	r0, r0, r4
34186de2:	bd38      	pop	{r3, r4, r5, pc}
34186de4:	f7fe fd18 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34186de8:	fbb0 f0f4 	udiv	r0, r0, r4
34186dec:	bd38      	pop	{r3, r4, r5, pc}
34186dee:	bf00      	nop
34186df0:	56028000 	.word	0x56028000
34186df4:	0702102c 	.word	0x0702102c
34186df8:	0700142c 	.word	0x0700142c
34186dfc:	07040c2c 	.word	0x07040c2c
34186e00:	0701102c 	.word	0x0701102c
34186e04:	0702082c 	.word	0x0702082c
34186e08:	07050c2c 	.word	0x07050c2c
34186e0c:	0705102c 	.word	0x0705102c
34186e10:	0703182c 	.word	0x0703182c
34186e14:	07030c2c 	.word	0x07030c2c
34186e18:	07020c2c 	.word	0x07020c2c
34186e1c:	0705082c 	.word	0x0705082c

34186e20 <HAL_RCCEx_GetPeriphCLKFreq>:
34186e20:	f100 4360 	add.w	r3, r0, #3758096384	@ 0xe0000000
34186e24:	430b      	orrs	r3, r1
34186e26:	f000 840d 	beq.w	34187644 <HAL_RCCEx_GetPeriphCLKFreq+0x824>
34186e2a:	4bc2      	ldr	r3, [pc, #776]	@ (34187134 <HAL_RCCEx_GetPeriphCLKFreq+0x314>)
34186e2c:	4298      	cmp	r0, r3
34186e2e:	f171 0300 	sbcs.w	r3, r1, #0
34186e32:	d333      	bcc.n	34186e9c <HAL_RCCEx_GetPeriphCLKFreq+0x7c>
34186e34:	2300      	movs	r3, #0
34186e36:	f44f 5280 	mov.w	r2, #4096	@ 0x1000
34186e3a:	4291      	cmp	r1, r2
34186e3c:	bf08      	it	eq
34186e3e:	4298      	cmpeq	r0, r3
34186e40:	f000 8357 	beq.w	341874f2 <HAL_RCCEx_GetPeriphCLKFreq+0x6d2>
34186e44:	4283      	cmp	r3, r0
34186e46:	418a      	sbcs	r2, r1
34186e48:	d374      	bcc.n	34186f34 <HAL_RCCEx_GetPeriphCLKFreq+0x114>
34186e4a:	2210      	movs	r2, #16
34186e4c:	4291      	cmp	r1, r2
34186e4e:	bf08      	it	eq
34186e50:	4298      	cmpeq	r0, r3
34186e52:	f000 83f4 	beq.w	3418763e <HAL_RCCEx_GetPeriphCLKFreq+0x81e>
34186e56:	4283      	cmp	r3, r0
34186e58:	418a      	sbcs	r2, r1
34186e5a:	f080 80d2 	bcs.w	34187002 <HAL_RCCEx_GetPeriphCLKFreq+0x1e2>
34186e5e:	f44f 7200 	mov.w	r2, #512	@ 0x200
34186e62:	4291      	cmp	r1, r2
34186e64:	bf08      	it	eq
34186e66:	4298      	cmpeq	r0, r3
34186e68:	f000 83f7 	beq.w	3418765a <HAL_RCCEx_GetPeriphCLKFreq+0x83a>
34186e6c:	4283      	cmp	r3, r0
34186e6e:	418a      	sbcs	r2, r1
34186e70:	f0c0 81b6 	bcc.w	341871e0 <HAL_RCCEx_GetPeriphCLKFreq+0x3c0>
34186e74:	2940      	cmp	r1, #64	@ 0x40
34186e76:	bf08      	it	eq
34186e78:	4298      	cmpeq	r0, r3
34186e7a:	f000 814d 	beq.w	34187118 <HAL_RCCEx_GetPeriphCLKFreq+0x2f8>
34186e7e:	f5b1 7f80 	cmp.w	r1, #256	@ 0x100
34186e82:	bf08      	it	eq
34186e84:	4298      	cmpeq	r0, r3
34186e86:	f000 8376 	beq.w	34187576 <HAL_RCCEx_GetPeriphCLKFreq+0x756>
34186e8a:	2300      	movs	r3, #0
34186e8c:	2920      	cmp	r1, #32
34186e8e:	bf08      	it	eq
34186e90:	4298      	cmpeq	r0, r3
34186e92:	f040 83e9 	bne.w	34187668 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186e96:	48a8      	ldr	r0, [pc, #672]	@ (34187138 <HAL_RCCEx_GetPeriphCLKFreq+0x318>)
34186e98:	f7ff baa8 	b.w	341863ec <RCCEx_GetSPICLKFreq>
34186e9c:	f5a0 3380 	sub.w	r3, r0, #65536	@ 0x10000
34186ea0:	430b      	orrs	r3, r1
34186ea2:	f000 8399 	beq.w	341875d8 <HAL_RCCEx_GetPeriphCLKFreq+0x7b8>
34186ea6:	f1b0 1f01 	cmp.w	r0, #65537	@ 0x10001
34186eaa:	f171 0300 	sbcs.w	r3, r1, #0
34186eae:	b510      	push	{r4, lr}
34186eb0:	d26b      	bcs.n	34186f8a <HAL_RCCEx_GetPeriphCLKFreq+0x16a>
34186eb2:	f5a0 7300 	sub.w	r3, r0, #512	@ 0x200
34186eb6:	430b      	orrs	r3, r1
34186eb8:	f000 8391 	beq.w	341875de <HAL_RCCEx_GetPeriphCLKFreq+0x7be>
34186ebc:	f240 2301 	movw	r3, #513	@ 0x201
34186ec0:	4298      	cmp	r0, r3
34186ec2:	f171 0300 	sbcs.w	r3, r1, #0
34186ec6:	f0c0 808a 	bcc.w	34186fde <HAL_RCCEx_GetPeriphCLKFreq+0x1be>
34186eca:	f5a0 5300 	sub.w	r3, r0, #8192	@ 0x2000
34186ece:	430b      	orrs	r3, r1
34186ed0:	f000 8349 	beq.w	34187566 <HAL_RCCEx_GetPeriphCLKFreq+0x746>
34186ed4:	f242 0301 	movw	r3, #8193	@ 0x2001
34186ed8:	4298      	cmp	r0, r3
34186eda:	f171 0300 	sbcs.w	r3, r1, #0
34186ede:	f080 815d 	bcs.w	3418719c <HAL_RCCEx_GetPeriphCLKFreq+0x37c>
34186ee2:	f5a0 6300 	sub.w	r3, r0, #2048	@ 0x800
34186ee6:	430b      	orrs	r3, r1
34186ee8:	f000 8144 	beq.w	34187174 <HAL_RCCEx_GetPeriphCLKFreq+0x354>
34186eec:	f5a0 5380 	sub.w	r3, r0, #4096	@ 0x1000
34186ef0:	430b      	orrs	r3, r1
34186ef2:	f000 8333 	beq.w	3418755c <HAL_RCCEx_GetPeriphCLKFreq+0x73c>
34186ef6:	f5a0 6080 	sub.w	r0, r0, #1024	@ 0x400
34186efa:	4308      	orrs	r0, r1
34186efc:	bf18      	it	ne
34186efe:	2000      	movne	r0, #0
34186f00:	d117      	bne.n	34186f32 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186f02:	4c8e      	ldr	r4, [pc, #568]	@ (3418713c <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186f04:	f8d4 314c 	ldr.w	r3, [r4, #332]	@ 0x14c
34186f08:	f003 0303 	and.w	r3, r3, #3
34186f0c:	2b02      	cmp	r3, #2
34186f0e:	f000 84ba 	beq.w	34187886 <HAL_RCCEx_GetPeriphCLKFreq+0xa66>
34186f12:	2b03      	cmp	r3, #3
34186f14:	f000 8496 	beq.w	34187844 <HAL_RCCEx_GetPeriphCLKFreq+0xa24>
34186f18:	2b01      	cmp	r3, #1
34186f1a:	f000 80d9 	beq.w	341870d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186f1e:	f7fc fa83 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34186f22:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186f24:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186f26:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186f2a:	40d0      	lsrs	r0, r2
34186f2c:	f003 0307 	and.w	r3, r3, #7
34186f30:	40d8      	lsrs	r0, r3
34186f32:	bd10      	pop	{r4, pc}
34186f34:	f44f 2200 	mov.w	r2, #524288	@ 0x80000
34186f38:	4291      	cmp	r1, r2
34186f3a:	bf08      	it	eq
34186f3c:	4298      	cmpeq	r0, r3
34186f3e:	f000 836b 	beq.w	34187618 <HAL_RCCEx_GetPeriphCLKFreq+0x7f8>
34186f42:	4283      	cmp	r3, r0
34186f44:	418a      	sbcs	r2, r1
34186f46:	d379      	bcc.n	3418703c <HAL_RCCEx_GetPeriphCLKFreq+0x21c>
34186f48:	f44f 3280 	mov.w	r2, #65536	@ 0x10000
34186f4c:	4291      	cmp	r1, r2
34186f4e:	bf08      	it	eq
34186f50:	4298      	cmpeq	r0, r3
34186f52:	f000 830d 	beq.w	34187570 <HAL_RCCEx_GetPeriphCLKFreq+0x750>
34186f56:	4283      	cmp	r3, r0
34186f58:	418a      	sbcs	r2, r1
34186f5a:	f0c0 815d 	bcc.w	34187218 <HAL_RCCEx_GetPeriphCLKFreq+0x3f8>
34186f5e:	f5b1 4f80 	cmp.w	r1, #16384	@ 0x4000
34186f62:	bf08      	it	eq
34186f64:	4298      	cmpeq	r0, r3
34186f66:	f000 80da 	beq.w	3418711e <HAL_RCCEx_GetPeriphCLKFreq+0x2fe>
34186f6a:	f5b1 4f00 	cmp.w	r1, #32768	@ 0x8000
34186f6e:	bf08      	it	eq
34186f70:	4298      	cmpeq	r0, r3
34186f72:	f000 836a 	beq.w	3418764a <HAL_RCCEx_GetPeriphCLKFreq+0x82a>
34186f76:	2300      	movs	r3, #0
34186f78:	f5b1 5f00 	cmp.w	r1, #8192	@ 0x2000
34186f7c:	bf08      	it	eq
34186f7e:	4298      	cmpeq	r0, r3
34186f80:	f040 8372 	bne.w	34187668 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186f84:	486e      	ldr	r0, [pc, #440]	@ (34187140 <HAL_RCCEx_GetPeriphCLKFreq+0x320>)
34186f86:	f7fe bfc5 	b.w	34185f14 <RCCEx_GetUSARTCLKFreq>
34186f8a:	f5a0 0300 	sub.w	r3, r0, #8388608	@ 0x800000
34186f8e:	430b      	orrs	r3, r1
34186f90:	f000 8301 	beq.w	34187596 <HAL_RCCEx_GetPeriphCLKFreq+0x776>
34186f94:	4b6b      	ldr	r3, [pc, #428]	@ (34187144 <HAL_RCCEx_GetPeriphCLKFreq+0x324>)
34186f96:	4298      	cmp	r0, r3
34186f98:	f171 0300 	sbcs.w	r3, r1, #0
34186f9c:	d26e      	bcs.n	3418707c <HAL_RCCEx_GetPeriphCLKFreq+0x25c>
34186f9e:	f5a0 1380 	sub.w	r3, r0, #1048576	@ 0x100000
34186fa2:	430b      	orrs	r3, r1
34186fa4:	f000 82a0 	beq.w	341874e8 <HAL_RCCEx_GetPeriphCLKFreq+0x6c8>
34186fa8:	4b67      	ldr	r3, [pc, #412]	@ (34187148 <HAL_RCCEx_GetPeriphCLKFreq+0x328>)
34186faa:	4298      	cmp	r0, r3
34186fac:	f171 0300 	sbcs.w	r3, r1, #0
34186fb0:	f080 8105 	bcs.w	341871be <HAL_RCCEx_GetPeriphCLKFreq+0x39e>
34186fb4:	f5a0 2380 	sub.w	r3, r0, #262144	@ 0x40000
34186fb8:	430b      	orrs	r3, r1
34186fba:	f000 80b3 	beq.w	34187124 <HAL_RCCEx_GetPeriphCLKFreq+0x304>
34186fbe:	f5a0 2300 	sub.w	r3, r0, #524288	@ 0x80000
34186fc2:	430b      	orrs	r3, r1
34186fc4:	f000 825f 	beq.w	34187486 <HAL_RCCEx_GetPeriphCLKFreq+0x666>
34186fc8:	f5a0 3000 	sub.w	r0, r0, #131072	@ 0x20000
34186fcc:	4308      	orrs	r0, r1
34186fce:	bf18      	it	ne
34186fd0:	2000      	movne	r0, #0
34186fd2:	d1ae      	bne.n	34186f32 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186fd4:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186fd8:	485c      	ldr	r0, [pc, #368]	@ (3418714c <HAL_RCCEx_GetPeriphCLKFreq+0x32c>)
34186fda:	f7ff bc33 	b.w	34186844 <RCCEx_GetI3CCLKFreq>
34186fde:	1e43      	subs	r3, r0, #1
34186fe0:	f141 32ff 	adc.w	r2, r1, #4294967295	@ 0xffffffff
34186fe4:	2b20      	cmp	r3, #32
34186fe6:	f172 0200 	sbcs.w	r2, r2, #0
34186fea:	f080 8630 	bcs.w	34187c4e <HAL_RCCEx_GetPeriphCLKFreq+0xe2e>
34186fee:	3801      	subs	r0, #1
34186ff0:	f141 31ff 	adc.w	r1, r1, #4294967295	@ 0xffffffff
34186ff4:	2b20      	cmp	r3, #32
34186ff6:	f171 0100 	sbcs.w	r1, r1, #0
34186ffa:	f0c0 811c 	bcc.w	34187236 <HAL_RCCEx_GetPeriphCLKFreq+0x416>
34186ffe:	2000      	movs	r0, #0
34187000:	bd10      	pop	{r4, pc}
34187002:	2202      	movs	r2, #2
34187004:	4291      	cmp	r1, r2
34187006:	bf08      	it	eq
34187008:	4298      	cmpeq	r0, r3
3418700a:	f000 82a4 	beq.w	34187556 <HAL_RCCEx_GetPeriphCLKFreq+0x736>
3418700e:	4283      	cmp	r3, r0
34187010:	418a      	sbcs	r2, r1
34187012:	f0c0 80f4 	bcc.w	341871fe <HAL_RCCEx_GetPeriphCLKFreq+0x3de>
34187016:	4299      	cmp	r1, r3
34187018:	bf08      	it	eq
3418701a:	f1b0 4f00 	cmpeq.w	r0, #2147483648	@ 0x80000000
3418701e:	f000 8086 	beq.w	3418712e <HAL_RCCEx_GetPeriphCLKFreq+0x30e>
34187022:	2901      	cmp	r1, #1
34187024:	bf08      	it	eq
34187026:	4298      	cmpeq	r0, r3
34187028:	f000 82b0 	beq.w	3418758c <HAL_RCCEx_GetPeriphCLKFreq+0x76c>
3418702c:	f100 4040 	add.w	r0, r0, #3221225472	@ 0xc0000000
34187030:	4308      	orrs	r0, r1
34187032:	f040 8319 	bne.w	34187668 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34187036:	4846      	ldr	r0, [pc, #280]	@ (34187150 <HAL_RCCEx_GetPeriphCLKFreq+0x330>)
34187038:	f7ff bca4 	b.w	34186984 <RCCEx_GetSDMMCCLKFreq>
3418703c:	f44f 0280 	mov.w	r2, #4194304	@ 0x400000
34187040:	4291      	cmp	r1, r2
34187042:	bf08      	it	eq
34187044:	4298      	cmpeq	r0, r3
34187046:	f000 82f7 	beq.w	34187638 <HAL_RCCEx_GetPeriphCLKFreq+0x818>
3418704a:	4283      	cmp	r3, r0
3418704c:	418a      	sbcs	r2, r1
3418704e:	d354      	bcc.n	341870fa <HAL_RCCEx_GetPeriphCLKFreq+0x2da>
34187050:	f5b1 1f80 	cmp.w	r1, #1048576	@ 0x100000
34187054:	bf08      	it	eq
34187056:	4298      	cmpeq	r0, r3
34187058:	d00d      	beq.n	34187076 <HAL_RCCEx_GetPeriphCLKFreq+0x256>
3418705a:	f5b1 1f00 	cmp.w	r1, #2097152	@ 0x200000
3418705e:	bf08      	it	eq
34187060:	4298      	cmpeq	r0, r3
34187062:	f040 8301 	bne.w	34187668 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34187066:	4a35      	ldr	r2, [pc, #212]	@ (3418713c <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34187068:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
3418706c:	f3c3 6300 	ubfx	r3, r3, #24, #1
34187070:	2b00      	cmp	r3, #0
34187072:	f040 82d7 	bne.w	34187624 <HAL_RCCEx_GetPeriphCLKFreq+0x804>
34187076:	4837      	ldr	r0, [pc, #220]	@ (34187154 <HAL_RCCEx_GetPeriphCLKFreq+0x334>)
34187078:	f7fe bed0 	b.w	34185e1c <RCCEx_GetOTGPHYCLKFreq>
3418707c:	f100 437c 	add.w	r3, r0, #4227858432	@ 0xfc000000
34187080:	430b      	orrs	r3, r1
34187082:	f000 823c 	beq.w	341874fe <HAL_RCCEx_GetPeriphCLKFreq+0x6de>
34187086:	4b34      	ldr	r3, [pc, #208]	@ (34187158 <HAL_RCCEx_GetPeriphCLKFreq+0x338>)
34187088:	4298      	cmp	r0, r3
3418708a:	f171 0300 	sbcs.w	r3, r1, #0
3418708e:	d223      	bcs.n	341870d8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b8>
34187090:	f100 437f 	add.w	r3, r0, #4278190080	@ 0xff000000
34187094:	430b      	orrs	r3, r1
34187096:	f000 81fb 	beq.w	34187490 <HAL_RCCEx_GetPeriphCLKFreq+0x670>
3418709a:	f100 407e 	add.w	r0, r0, #4261412864	@ 0xfe000000
3418709e:	4308      	orrs	r0, r1
341870a0:	bf18      	it	ne
341870a2:	2000      	movne	r0, #0
341870a4:	f47f af45 	bne.w	34186f32 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341870a8:	4c24      	ldr	r4, [pc, #144]	@ (3418713c <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
341870aa:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
341870ae:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
341870b2:	f5b3 2f80 	cmp.w	r3, #262144	@ 0x40000
341870b6:	f000 8579 	beq.w	34187bac <HAL_RCCEx_GetPeriphCLKFreq+0xd8c>
341870ba:	f200 82fd 	bhi.w	341876b8 <HAL_RCCEx_GetPeriphCLKFreq+0x898>
341870be:	f5b3 3f00 	cmp.w	r3, #131072	@ 0x20000
341870c2:	f000 8539 	beq.w	34187b38 <HAL_RCCEx_GetPeriphCLKFreq+0xd18>
341870c6:	f200 84be 	bhi.w	34187a46 <HAL_RCCEx_GetPeriphCLKFreq+0xc26>
341870ca:	2b00      	cmp	r3, #0
341870cc:	f000 857b 	beq.w	34187bc6 <HAL_RCCEx_GetPeriphCLKFreq+0xda6>
341870d0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341870d4:	f7fe bd14 	b.w	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
341870d8:	f100 4378 	add.w	r3, r0, #4160749568	@ 0xf8000000
341870dc:	430b      	orrs	r3, r1
341870de:	f000 8223 	beq.w	34187528 <HAL_RCCEx_GetPeriphCLKFreq+0x708>
341870e2:	f100 4070 	add.w	r0, r0, #4026531840	@ 0xf0000000
341870e6:	4308      	orrs	r0, r1
341870e8:	bf18      	it	ne
341870ea:	2000      	movne	r0, #0
341870ec:	f47f af21 	bne.w	34186f32 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341870f0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341870f4:	4819      	ldr	r0, [pc, #100]	@ (3418715c <HAL_RCCEx_GetPeriphCLKFreq+0x33c>)
341870f6:	f7ff bae5 	b.w	341866c4 <RCCEx_GetSAICLKFreq>
341870fa:	f5b1 0f00 	cmp.w	r1, #8388608	@ 0x800000
341870fe:	bf08      	it	eq
34187100:	4298      	cmpeq	r0, r3
34187102:	f000 81f9 	beq.w	341874f8 <HAL_RCCEx_GetPeriphCLKFreq+0x6d8>
34187106:	f1b1 7f80 	cmp.w	r1, #16777216	@ 0x1000000
3418710a:	bf08      	it	eq
3418710c:	4298      	cmpeq	r0, r3
3418710e:	f040 82ab 	bne.w	34187668 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34187112:	4813      	ldr	r0, [pc, #76]	@ (34187160 <HAL_RCCEx_GetPeriphCLKFreq+0x340>)
34187114:	f7fe bdf8 	b.w	34185d08 <RCCEx_GetXSPICLKFreq>
34187118:	4812      	ldr	r0, [pc, #72]	@ (34187164 <HAL_RCCEx_GetPeriphCLKFreq+0x344>)
3418711a:	f7ff b967 	b.w	341863ec <RCCEx_GetSPICLKFreq>
3418711e:	4812      	ldr	r0, [pc, #72]	@ (34187168 <HAL_RCCEx_GetPeriphCLKFreq+0x348>)
34187120:	f7ff b82c 	b.w	3418617c <RCCEx_GetUARTCLKFreq>
34187124:	4811      	ldr	r0, [pc, #68]	@ (3418716c <HAL_RCCEx_GetPeriphCLKFreq+0x34c>)
34187126:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418712a:	f7ff bd77 	b.w	34186c1c <RCCEx_GetLPTIMCLKFreq>
3418712e:	4810      	ldr	r0, [pc, #64]	@ (34187170 <HAL_RCCEx_GetPeriphCLKFreq+0x350>)
34187130:	f7ff bc28 	b.w	34186984 <RCCEx_GetSDMMCCLKFreq>
34187134:	20000001 	.word	0x20000001
34187138:	07001420 	.word	0x07001420
3418713c:	56028000 	.word	0x56028000
34187140:	07001430 	.word	0x07001430
34187144:	00800001 	.word	0x00800001
34187148:	00100001 	.word	0x00100001
3418714c:	0700140c 	.word	0x0700140c
34187150:	0300001c 	.word	0x0300001c
34187154:	03001414 	.word	0x03001414
34187158:	04000001 	.word	0x04000001
3418715c:	07001418 	.word	0x07001418
34187160:	03000814 	.word	0x03000814
34187164:	07001820 	.word	0x07001820
34187168:	07001830 	.word	0x07001830
3418716c:	0700082c 	.word	0x0700082c
34187170:	0300041c 	.word	0x0300041c
34187174:	4bd3      	ldr	r3, [pc, #844]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187176:	f8d3 314c 	ldr.w	r3, [r3, #332]	@ 0x14c
3418717a:	f003 0330 	and.w	r3, r3, #48	@ 0x30
3418717e:	2b20      	cmp	r3, #32
34187180:	f000 83be 	beq.w	34187900 <HAL_RCCEx_GetPeriphCLKFreq+0xae0>
34187184:	f200 82bf 	bhi.w	34187706 <HAL_RCCEx_GetPeriphCLKFreq+0x8e6>
34187188:	2b00      	cmp	r3, #0
3418718a:	d1a1      	bne.n	341870d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
3418718c:	f7fc f94c 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34187190:	4bcc      	ldr	r3, [pc, #816]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187192:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187194:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187198:	40d8      	lsrs	r0, r3
3418719a:	bd10      	pop	{r4, pc}
3418719c:	f5a0 4380 	sub.w	r3, r0, #16384	@ 0x4000
341871a0:	430b      	orrs	r3, r1
341871a2:	f000 81eb 	beq.w	3418757c <HAL_RCCEx_GetPeriphCLKFreq+0x75c>
341871a6:	f5a0 4000 	sub.w	r0, r0, #32768	@ 0x8000
341871aa:	4308      	orrs	r0, r1
341871ac:	bf18      	it	ne
341871ae:	2000      	movne	r0, #0
341871b0:	f47f aebf 	bne.w	34186f32 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341871b4:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341871b8:	48c3      	ldr	r0, [pc, #780]	@ (341874c8 <HAL_RCCEx_GetPeriphCLKFreq+0x6a8>)
341871ba:	f7ff bc57 	b.w	34186a6c <RCCEx_GetI2CCLKFreq>
341871be:	f5a0 1300 	sub.w	r3, r0, #2097152	@ 0x200000
341871c2:	430b      	orrs	r3, r1
341871c4:	f000 8244 	beq.w	34187650 <HAL_RCCEx_GetPeriphCLKFreq+0x830>
341871c8:	f5a0 0080 	sub.w	r0, r0, #4194304	@ 0x400000
341871cc:	4308      	orrs	r0, r1
341871ce:	bf18      	it	ne
341871d0:	2000      	movne	r0, #0
341871d2:	f47f aeae 	bne.w	34186f32 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341871d6:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341871da:	48bc      	ldr	r0, [pc, #752]	@ (341874cc <HAL_RCCEx_GetPeriphCLKFreq+0x6ac>)
341871dc:	f7ff bd1e 	b.w	34186c1c <RCCEx_GetLPTIMCLKFreq>
341871e0:	f5b1 6f80 	cmp.w	r1, #1024	@ 0x400
341871e4:	bf08      	it	eq
341871e6:	4298      	cmpeq	r0, r3
341871e8:	f000 81cd 	beq.w	34187586 <HAL_RCCEx_GetPeriphCLKFreq+0x766>
341871ec:	f5b1 6f00 	cmp.w	r1, #2048	@ 0x800
341871f0:	bf08      	it	eq
341871f2:	4298      	cmpeq	r0, r3
341871f4:	f040 8238 	bne.w	34187668 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341871f8:	48b5      	ldr	r0, [pc, #724]	@ (341874d0 <HAL_RCCEx_GetPeriphCLKFreq+0x6b0>)
341871fa:	f7fe bfbf 	b.w	3418617c <RCCEx_GetUARTCLKFreq>
341871fe:	2904      	cmp	r1, #4
34187200:	bf08      	it	eq
34187202:	4298      	cmpeq	r0, r3
34187204:	f000 81c4 	beq.w	34187590 <HAL_RCCEx_GetPeriphCLKFreq+0x770>
34187208:	2908      	cmp	r1, #8
3418720a:	bf08      	it	eq
3418720c:	4298      	cmpeq	r0, r3
3418720e:	f040 822b 	bne.w	34187668 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34187212:	48b0      	ldr	r0, [pc, #704]	@ (341874d4 <HAL_RCCEx_GetPeriphCLKFreq+0x6b4>)
34187214:	f7ff b8ea 	b.w	341863ec <RCCEx_GetSPICLKFreq>
34187218:	f5b1 3f00 	cmp.w	r1, #131072	@ 0x20000
3418721c:	bf08      	it	eq
3418721e:	4298      	cmpeq	r0, r3
34187220:	f000 821e 	beq.w	34187660 <HAL_RCCEx_GetPeriphCLKFreq+0x840>
34187224:	f5b1 2f80 	cmp.w	r1, #262144	@ 0x40000
34187228:	bf08      	it	eq
3418722a:	4298      	cmpeq	r0, r3
3418722c:	f040 821c 	bne.w	34187668 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34187230:	48a9      	ldr	r0, [pc, #676]	@ (341874d8 <HAL_RCCEx_GetPeriphCLKFreq+0x6b8>)
34187232:	f7fe bdf3 	b.w	34185e1c <RCCEx_GetOTGPHYCLKFreq>
34187236:	2b1f      	cmp	r3, #31
34187238:	f63f aee1 	bhi.w	34186ffe <HAL_RCCEx_GetPeriphCLKFreq+0x1de>
3418723c:	a201      	add	r2, pc, #4	@ (adr r2, 34187244 <HAL_RCCEx_GetPeriphCLKFreq+0x424>)
3418723e:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
34187242:	bf00      	nop
34187244:	3418744d 	.word	0x3418744d
34187248:	3418735f 	.word	0x3418735f
3418724c:	34186fff 	.word	0x34186fff
34187250:	341870d1 	.word	0x341870d1
34187254:	34186fff 	.word	0x34186fff
34187258:	34186fff 	.word	0x34186fff
3418725c:	34186fff 	.word	0x34186fff
34187260:	34187321 	.word	0x34187321
34187264:	34186fff 	.word	0x34186fff
34187268:	34186fff 	.word	0x34186fff
3418726c:	34186fff 	.word	0x34186fff
34187270:	34186fff 	.word	0x34186fff
34187274:	34186fff 	.word	0x34186fff
34187278:	34186fff 	.word	0x34186fff
3418727c:	34186fff 	.word	0x34186fff
34187280:	341872ef 	.word	0x341872ef
34187284:	34186fff 	.word	0x34186fff
34187288:	34186fff 	.word	0x34186fff
3418728c:	34186fff 	.word	0x34186fff
34187290:	34186fff 	.word	0x34186fff
34187294:	34186fff 	.word	0x34186fff
34187298:	34186fff 	.word	0x34186fff
3418729c:	34186fff 	.word	0x34186fff
341872a0:	34186fff 	.word	0x34186fff
341872a4:	34186fff 	.word	0x34186fff
341872a8:	34186fff 	.word	0x34186fff
341872ac:	34186fff 	.word	0x34186fff
341872b0:	34186fff 	.word	0x34186fff
341872b4:	34186fff 	.word	0x34186fff
341872b8:	34186fff 	.word	0x34186fff
341872bc:	34186fff 	.word	0x34186fff
341872c0:	341872c5 	.word	0x341872c5
341872c4:	4c7f      	ldr	r4, [pc, #508]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341872c6:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
341872ca:	f403 5340 	and.w	r3, r3, #12288	@ 0x3000
341872ce:	f5b3 5f00 	cmp.w	r3, #8192	@ 0x2000
341872d2:	f000 8334 	beq.w	3418793e <HAL_RCCEx_GetPeriphCLKFreq+0xb1e>
341872d6:	f200 8247 	bhi.w	34187768 <HAL_RCCEx_GetPeriphCLKFreq+0x948>
341872da:	2b00      	cmp	r3, #0
341872dc:	f47f aef8 	bne.w	341870d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341872e0:	f7fc f8a2 	bl	34183428 <HAL_RCC_GetSysClockFreq>
341872e4:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341872e6:	f3c3 5302 	ubfx	r3, r3, #20, #3
341872ea:	40d8      	lsrs	r0, r3
341872ec:	bd10      	pop	{r4, pc}
341872ee:	4c75      	ldr	r4, [pc, #468]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341872f0:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
341872f4:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341872f8:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341872fc:	f000 833d 	beq.w	3418797a <HAL_RCCEx_GetPeriphCLKFreq+0xb5a>
34187300:	f200 823d 	bhi.w	3418777e <HAL_RCCEx_GetPeriphCLKFreq+0x95e>
34187304:	2b00      	cmp	r3, #0
34187306:	f47f aee3 	bne.w	341870d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
3418730a:	f7fc f88d 	bl	34183428 <HAL_RCC_GetSysClockFreq>
3418730e:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34187310:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187312:	f3c2 5202 	ubfx	r2, r2, #20, #3
34187316:	40d0      	lsrs	r0, r2
34187318:	f3c3 4302 	ubfx	r3, r3, #16, #3
3418731c:	40d8      	lsrs	r0, r3
3418731e:	bd10      	pop	{r4, pc}
34187320:	4a68      	ldr	r2, [pc, #416]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187322:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
34187326:	f410 3000 	ands.w	r0, r0, #131072	@ 0x20000
3418732a:	f43f ae02 	beq.w	34186f32 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418732e:	f8d2 3108 	ldr.w	r3, [r2, #264]	@ 0x108
34187332:	f8d2 2108 	ldr.w	r2, [r2, #264]	@ 0x108
34187336:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418733a:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
3418733e:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
34187342:	f103 0401 	add.w	r4, r3, #1
34187346:	f000 8465 	beq.w	34187c14 <HAL_RCCEx_GetPeriphCLKFreq+0xdf4>
3418734a:	f200 8352 	bhi.w	341879f2 <HAL_RCCEx_GetPeriphCLKFreq+0xbd2>
3418734e:	2a00      	cmp	r2, #0
34187350:	f000 844d 	beq.w	34187bee <HAL_RCCEx_GetPeriphCLKFreq+0xdce>
34187354:	f7fe f9a6 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34187358:	fbb0 f0f4 	udiv	r0, r0, r4
3418735c:	bd10      	pop	{r4, pc}
3418735e:	4b59      	ldr	r3, [pc, #356]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187360:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
34187364:	f003 0307 	and.w	r3, r3, #7
34187368:	3b01      	subs	r3, #1
3418736a:	2b06      	cmp	r3, #6
3418736c:	f200 85c3 	bhi.w	34187ef6 <HAL_RCCEx_GetPeriphCLKFreq+0x10d6>
34187370:	a201      	add	r2, pc, #4	@ (adr r2, 34187378 <HAL_RCCEx_GetPeriphCLKFreq+0x558>)
34187372:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
34187376:	bf00      	nop
34187378:	341870d1 	.word	0x341870d1
3418737c:	341873c1 	.word	0x341873c1
34187380:	341873ff 	.word	0x341873ff
34187384:	341873b1 	.word	0x341873b1
34187388:	34187399 	.word	0x34187399
3418738c:	34187395 	.word	0x34187395
34187390:	3418743d 	.word	0x3418743d
34187394:	4851      	ldr	r0, [pc, #324]	@ (341874dc <HAL_RCCEx_GetPeriphCLKFreq+0x6bc>)
34187396:	bd10      	pop	{r4, pc}
34187398:	4a4a      	ldr	r2, [pc, #296]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418739a:	6853      	ldr	r3, [r2, #4]
3418739c:	f013 0308 	ands.w	r3, r3, #8
341873a0:	f000 845d 	beq.w	34187c5e <HAL_RCCEx_GetPeriphCLKFreq+0xe3e>
341873a4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341873a6:	484e      	ldr	r0, [pc, #312]	@ (341874e0 <HAL_RCCEx_GetPeriphCLKFreq+0x6c0>)
341873a8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341873ac:	40d8      	lsrs	r0, r3
341873ae:	bd10      	pop	{r4, pc}
341873b0:	4b44      	ldr	r3, [pc, #272]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341873b2:	685b      	ldr	r3, [r3, #4]
341873b4:	f013 0304 	ands.w	r3, r3, #4
341873b8:	f040 8457 	bne.w	34187c6a <HAL_RCCEx_GetPeriphCLKFreq+0xe4a>
341873bc:	4618      	mov	r0, r3
341873be:	bd10      	pop	{r4, pc}
341873c0:	4a40      	ldr	r2, [pc, #256]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341873c2:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341873c6:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
341873ca:	f000 843c 	beq.w	34187c46 <HAL_RCCEx_GetPeriphCLKFreq+0xe26>
341873ce:	f8d2 00dc 	ldr.w	r0, [r2, #220]	@ 0xdc
341873d2:	f8d2 30dc 	ldr.w	r3, [r2, #220]	@ 0xdc
341873d6:	f3c0 4007 	ubfx	r0, r0, #16, #8
341873da:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341873de:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341873e2:	f100 0401 	add.w	r4, r0, #1
341873e6:	f000 855c 	beq.w	34187ea2 <HAL_RCCEx_GetPeriphCLKFreq+0x1082>
341873ea:	f200 8513 	bhi.w	34187e14 <HAL_RCCEx_GetPeriphCLKFreq+0xff4>
341873ee:	2b00      	cmp	r3, #0
341873f0:	f000 855c 	beq.w	34187eac <HAL_RCCEx_GetPeriphCLKFreq+0x108c>
341873f4:	f7fe f956 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
341873f8:	fbb0 f0f4 	udiv	r0, r0, r4
341873fc:	bd10      	pop	{r4, pc}
341873fe:	4a31      	ldr	r2, [pc, #196]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187400:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187404:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34187408:	f000 841f 	beq.w	34187c4a <HAL_RCCEx_GetPeriphCLKFreq+0xe2a>
3418740c:	f8d2 00e0 	ldr.w	r0, [r2, #224]	@ 0xe0
34187410:	f8d2 30e0 	ldr.w	r3, [r2, #224]	@ 0xe0
34187414:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187418:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418741c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187420:	f100 0401 	add.w	r4, r0, #1
34187424:	f000 8521 	beq.w	34187e6a <HAL_RCCEx_GetPeriphCLKFreq+0x104a>
34187428:	f200 8504 	bhi.w	34187e34 <HAL_RCCEx_GetPeriphCLKFreq+0x1014>
3418742c:	2b00      	cmp	r3, #0
3418742e:	f000 8551 	beq.w	34187ed4 <HAL_RCCEx_GetPeriphCLKFreq+0x10b4>
34187432:	f7fe f937 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34187436:	fbb0 f0f4 	udiv	r0, r0, r4
3418743a:	bd10      	pop	{r4, pc}
3418743c:	f7fb fff4 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34187440:	4b20      	ldr	r3, [pc, #128]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187442:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187444:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187448:	40d8      	lsrs	r0, r3
3418744a:	bd10      	pop	{r4, pc}
3418744c:	4c1d      	ldr	r4, [pc, #116]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418744e:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34187452:	f003 0370 	and.w	r3, r3, #112	@ 0x70
34187456:	2b40      	cmp	r3, #64	@ 0x40
34187458:	f000 8367 	beq.w	34187b2a <HAL_RCCEx_GetPeriphCLKFreq+0xd0a>
3418745c:	f200 8118 	bhi.w	34187690 <HAL_RCCEx_GetPeriphCLKFreq+0x870>
34187460:	2b20      	cmp	r3, #32
34187462:	f000 83b7 	beq.w	34187bd4 <HAL_RCCEx_GetPeriphCLKFreq+0xdb4>
34187466:	f200 82cd 	bhi.w	34187a04 <HAL_RCCEx_GetPeriphCLKFreq+0xbe4>
3418746a:	2b00      	cmp	r3, #0
3418746c:	f000 838b 	beq.w	34187b86 <HAL_RCCEx_GetPeriphCLKFreq+0xd66>
34187470:	f7fe fb46 	bl	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
34187474:	4b13      	ldr	r3, [pc, #76]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187476:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
3418747a:	f3c3 2307 	ubfx	r3, r3, #8, #8
3418747e:	3301      	adds	r3, #1
34187480:	fbb0 f0f3 	udiv	r0, r0, r3
34187484:	bd10      	pop	{r4, pc}
34187486:	4817      	ldr	r0, [pc, #92]	@ (341874e4 <HAL_RCCEx_GetPeriphCLKFreq+0x6c4>)
34187488:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418748c:	f7ff bbc6 	b.w	34186c1c <RCCEx_GetLPTIMCLKFreq>
34187490:	4b0c      	ldr	r3, [pc, #48]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187492:	f8d3 3150 	ldr.w	r3, [r3, #336]	@ 0x150
34187496:	f003 7340 	and.w	r3, r3, #50331648	@ 0x3000000
3418749a:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
3418749e:	f000 8210 	beq.w	341878c2 <HAL_RCCEx_GetPeriphCLKFreq+0xaa2>
341874a2:	f200 8120 	bhi.w	341876e6 <HAL_RCCEx_GetPeriphCLKFreq+0x8c6>
341874a6:	2b00      	cmp	r3, #0
341874a8:	f47f ae12 	bne.w	341870d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341874ac:	f7fb ffbc 	bl	34183428 <HAL_RCC_GetSysClockFreq>
341874b0:	4b04      	ldr	r3, [pc, #16]	@ (341874c4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341874b2:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341874b4:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341874b6:	f3c2 5202 	ubfx	r2, r2, #20, #3
341874ba:	f3c3 4302 	ubfx	r3, r3, #16, #3
341874be:	40d0      	lsrs	r0, r2
341874c0:	40d8      	lsrs	r0, r3
341874c2:	bd10      	pop	{r4, pc}
341874c4:	56028000 	.word	0x56028000
341874c8:	07000c0c 	.word	0x07000c0c
341874cc:	0700182c 	.word	0x0700182c
341874d0:	07000c30 	.word	0x07000c30
341874d4:	07000c20 	.word	0x07000c20
341874d8:	03000c14 	.word	0x03000c14
341874dc:	00bb8000 	.word	0x00bb8000
341874e0:	03d09000 	.word	0x03d09000
341874e4:	07000c2c 	.word	0x07000c2c
341874e8:	48c0      	ldr	r0, [pc, #768]	@ (341877ec <HAL_RCCEx_GetPeriphCLKFreq+0x9cc>)
341874ea:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341874ee:	f7ff bb95 	b.w	34186c1c <RCCEx_GetLPTIMCLKFreq>
341874f2:	48bf      	ldr	r0, [pc, #764]	@ (341877f0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d0>)
341874f4:	f7fe be42 	b.w	3418617c <RCCEx_GetUARTCLKFreq>
341874f8:	48be      	ldr	r0, [pc, #760]	@ (341877f4 <HAL_RCCEx_GetPeriphCLKFreq+0x9d4>)
341874fa:	f7fe bc05 	b.w	34185d08 <RCCEx_GetXSPICLKFreq>
341874fe:	4abe      	ldr	r2, [pc, #760]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187500:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
34187504:	f003 0330 	and.w	r3, r3, #48	@ 0x30
34187508:	2b20      	cmp	r3, #32
3418750a:	f000 8254 	beq.w	341879b6 <HAL_RCCEx_GetPeriphCLKFreq+0xb96>
3418750e:	f200 811c 	bhi.w	3418774a <HAL_RCCEx_GetPeriphCLKFreq+0x92a>
34187512:	2b00      	cmp	r3, #0
34187514:	f47f addc 	bne.w	341870d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34187518:	f7fb ff86 	bl	34183428 <HAL_RCC_GetSysClockFreq>
3418751c:	4bb6      	ldr	r3, [pc, #728]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418751e:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187520:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187524:	40d8      	lsrs	r0, r3
34187526:	bd10      	pop	{r4, pc}
34187528:	4bb3      	ldr	r3, [pc, #716]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418752a:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
3418752e:	f403 7340 	and.w	r3, r3, #768	@ 0x300
34187532:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
34187536:	f000 819d 	beq.w	34187874 <HAL_RCCEx_GetPeriphCLKFreq+0xa54>
3418753a:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
3418753e:	f000 818a 	beq.w	34187856 <HAL_RCCEx_GetPeriphCLKFreq+0xa36>
34187542:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
34187546:	f040 8184 	bne.w	34187852 <HAL_RCCEx_GetPeriphCLKFreq+0xa32>
3418754a:	4bab      	ldr	r3, [pc, #684]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418754c:	6858      	ldr	r0, [r3, #4]
3418754e:	f3c0 0040 	ubfx	r0, r0, #1, #1
34187552:	03c0      	lsls	r0, r0, #15
34187554:	bd10      	pop	{r4, pc}
34187556:	48a9      	ldr	r0, [pc, #676]	@ (341877fc <HAL_RCCEx_GetPeriphCLKFreq+0x9dc>)
34187558:	f7fe bf48 	b.w	341863ec <RCCEx_GetSPICLKFreq>
3418755c:	48a8      	ldr	r0, [pc, #672]	@ (34187800 <HAL_RCCEx_GetPeriphCLKFreq+0x9e0>)
3418755e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34187562:	f7ff ba83 	b.w	34186a6c <RCCEx_GetI2CCLKFreq>
34187566:	48a7      	ldr	r0, [pc, #668]	@ (34187804 <HAL_RCCEx_GetPeriphCLKFreq+0x9e4>)
34187568:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418756c:	f7ff ba7e 	b.w	34186a6c <RCCEx_GetI2CCLKFreq>
34187570:	48a5      	ldr	r0, [pc, #660]	@ (34187808 <HAL_RCCEx_GetPeriphCLKFreq+0x9e8>)
34187572:	f7fe be03 	b.w	3418617c <RCCEx_GetUARTCLKFreq>
34187576:	48a5      	ldr	r0, [pc, #660]	@ (3418780c <HAL_RCCEx_GetPeriphCLKFreq+0x9ec>)
34187578:	f7fe bccc 	b.w	34185f14 <RCCEx_GetUSARTCLKFreq>
3418757c:	48a4      	ldr	r0, [pc, #656]	@ (34187810 <HAL_RCCEx_GetPeriphCLKFreq+0x9f0>)
3418757e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34187582:	f7ff ba73 	b.w	34186a6c <RCCEx_GetI2CCLKFreq>
34187586:	48a3      	ldr	r0, [pc, #652]	@ (34187814 <HAL_RCCEx_GetPeriphCLKFreq+0x9f4>)
34187588:	f7fe bcc4 	b.w	34185f14 <RCCEx_GetUSARTCLKFreq>
3418758c:	f7fe bb48 	b.w	34185c20 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34187590:	48a1      	ldr	r0, [pc, #644]	@ (34187818 <HAL_RCCEx_GetPeriphCLKFreq+0x9f8>)
34187592:	f7fe bf2b 	b.w	341863ec <RCCEx_GetSPICLKFreq>
34187596:	4a98      	ldr	r2, [pc, #608]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187598:	f8d2 3178 	ldr.w	r3, [r2, #376]	@ 0x178
3418759c:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
341875a0:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
341875a4:	f000 8273 	beq.w	34187a8e <HAL_RCCEx_GetPeriphCLKFreq+0xc6e>
341875a8:	d860      	bhi.n	3418766c <HAL_RCCEx_GetPeriphCLKFreq+0x84c>
341875aa:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
341875ae:	f43f ad8f 	beq.w	341870d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341875b2:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
341875b6:	f000 829a 	beq.w	34187aee <HAL_RCCEx_GetPeriphCLKFreq+0xcce>
341875ba:	2b00      	cmp	r3, #0
341875bc:	f040 8351 	bne.w	34187c62 <HAL_RCCEx_GetPeriphCLKFreq+0xe42>
341875c0:	f7fb ff32 	bl	34183428 <HAL_RCC_GetSysClockFreq>
341875c4:	4b8c      	ldr	r3, [pc, #560]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341875c6:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341875c8:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341875ca:	f3c2 5202 	ubfx	r2, r2, #20, #3
341875ce:	f3c3 3302 	ubfx	r3, r3, #12, #3
341875d2:	40d0      	lsrs	r0, r2
341875d4:	40d8      	lsrs	r0, r3
341875d6:	bd10      	pop	{r4, pc}
341875d8:	4890      	ldr	r0, [pc, #576]	@ (3418781c <HAL_RCCEx_GetPeriphCLKFreq+0x9fc>)
341875da:	f7ff b933 	b.w	34186844 <RCCEx_GetI3CCLKFreq>
341875de:	4c86      	ldr	r4, [pc, #536]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341875e0:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
341875e4:	f003 0303 	and.w	r3, r3, #3
341875e8:	2b02      	cmp	r3, #2
341875ea:	f000 80dd 	beq.w	341877a8 <HAL_RCCEx_GetPeriphCLKFreq+0x988>
341875ee:	2b03      	cmp	r3, #3
341875f0:	f000 80d4 	beq.w	3418779c <HAL_RCCEx_GetPeriphCLKFreq+0x97c>
341875f4:	2b01      	cmp	r3, #1
341875f6:	f000 80f5 	beq.w	341877e4 <HAL_RCCEx_GetPeriphCLKFreq+0x9c4>
341875fa:	f7fb ff15 	bl	34183428 <HAL_RCC_GetSysClockFreq>
341875fe:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187600:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187604:	40d8      	lsrs	r0, r3
34187606:	4b7c      	ldr	r3, [pc, #496]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187608:	f8d3 3148 	ldr.w	r3, [r3, #328]	@ 0x148
3418760c:	f3c3 1303 	ubfx	r3, r3, #4, #4
34187610:	3301      	adds	r3, #1
34187612:	fbb0 f0f3 	udiv	r0, r0, r3
34187616:	bd10      	pop	{r4, pc}
34187618:	4a77      	ldr	r2, [pc, #476]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418761a:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
3418761e:	03d9      	lsls	r1, r3, #15
34187620:	f57f ae06 	bpl.w	34187230 <HAL_RCCEx_GetPeriphCLKFreq+0x410>
34187624:	6850      	ldr	r0, [r2, #4]
34187626:	f010 0010 	ands.w	r0, r0, #16
3418762a:	d01c      	beq.n	34187666 <HAL_RCCEx_GetPeriphCLKFreq+0x846>
3418762c:	6d53      	ldr	r3, [r2, #84]	@ 0x54
3418762e:	065b      	lsls	r3, r3, #25
34187630:	f100 822b 	bmi.w	34187a8a <HAL_RCCEx_GetPeriphCLKFreq+0xc6a>
34187634:	487a      	ldr	r0, [pc, #488]	@ (34187820 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
34187636:	4770      	bx	lr
34187638:	487a      	ldr	r0, [pc, #488]	@ (34187824 <HAL_RCCEx_GetPeriphCLKFreq+0xa04>)
3418763a:	f7fe bb65 	b.w	34185d08 <RCCEx_GetXSPICLKFreq>
3418763e:	487a      	ldr	r0, [pc, #488]	@ (34187828 <HAL_RCCEx_GetPeriphCLKFreq+0xa08>)
34187640:	f7fe bed4 	b.w	341863ec <RCCEx_GetSPICLKFreq>
34187644:	4879      	ldr	r0, [pc, #484]	@ (3418782c <HAL_RCCEx_GetPeriphCLKFreq+0xa0c>)
34187646:	f7ff b83d 	b.w	341866c4 <RCCEx_GetSAICLKFreq>
3418764a:	4879      	ldr	r0, [pc, #484]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0xa10>)
3418764c:	f7fe bd96 	b.w	3418617c <RCCEx_GetUARTCLKFreq>
34187650:	4878      	ldr	r0, [pc, #480]	@ (34187834 <HAL_RCCEx_GetPeriphCLKFreq+0xa14>)
34187652:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34187656:	f7ff bae1 	b.w	34186c1c <RCCEx_GetLPTIMCLKFreq>
3418765a:	4877      	ldr	r0, [pc, #476]	@ (34187838 <HAL_RCCEx_GetPeriphCLKFreq+0xa18>)
3418765c:	f7fe bc5a 	b.w	34185f14 <RCCEx_GetUSARTCLKFreq>
34187660:	4876      	ldr	r0, [pc, #472]	@ (3418783c <HAL_RCCEx_GetPeriphCLKFreq+0xa1c>)
34187662:	f7fe bc57 	b.w	34185f14 <RCCEx_GetUSARTCLKFreq>
34187666:	4770      	bx	lr
34187668:	2000      	movs	r0, #0
3418766a:	4770      	bx	lr
3418766c:	f5b3 6fa0 	cmp.w	r3, #1280	@ 0x500
34187670:	f000 8236 	beq.w	34187ae0 <HAL_RCCEx_GetPeriphCLKFreq+0xcc0>
34187674:	f5b3 6fc0 	cmp.w	r3, #1536	@ 0x600
34187678:	f000 8227 	beq.w	34187aca <HAL_RCCEx_GetPeriphCLKFreq+0xcaa>
3418767c:	f5b3 6f80 	cmp.w	r3, #1024	@ 0x400
34187680:	f040 82eb 	bne.w	34187c5a <HAL_RCCEx_GetPeriphCLKFreq+0xe3a>
34187684:	4b5c      	ldr	r3, [pc, #368]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187686:	6858      	ldr	r0, [r3, #4]
34187688:	f3c0 0040 	ubfx	r0, r0, #1, #1
3418768c:	03c0      	lsls	r0, r0, #15
3418768e:	bd10      	pop	{r4, pc}
34187690:	2b60      	cmp	r3, #96	@ 0x60
34187692:	f000 8276 	beq.w	34187b82 <HAL_RCCEx_GetPeriphCLKFreq+0xd62>
34187696:	2b70      	cmp	r3, #112	@ 0x70
34187698:	f000 826c 	beq.w	34187b74 <HAL_RCCEx_GetPeriphCLKFreq+0xd54>
3418769c:	2b50      	cmp	r3, #80	@ 0x50
3418769e:	f040 82ce 	bne.w	34187c3e <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
341876a2:	6860      	ldr	r0, [r4, #4]
341876a4:	f010 0008 	ands.w	r0, r0, #8
341876a8:	f43f aee4 	beq.w	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341876ac:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
341876ae:	4864      	ldr	r0, [pc, #400]	@ (34187840 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
341876b0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341876b4:	40d8      	lsrs	r0, r3
341876b6:	e6dd      	b.n	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341876b8:	f5b3 2fc0 	cmp.w	r3, #393216	@ 0x60000
341876bc:	f000 8295 	beq.w	34187bea <HAL_RCCEx_GetPeriphCLKFreq+0xdca>
341876c0:	f5b3 2fe0 	cmp.w	r3, #458752	@ 0x70000
341876c4:	f000 8278 	beq.w	34187bb8 <HAL_RCCEx_GetPeriphCLKFreq+0xd98>
341876c8:	f5b3 2fa0 	cmp.w	r3, #327680	@ 0x50000
341876cc:	f040 82d7 	bne.w	34187c7e <HAL_RCCEx_GetPeriphCLKFreq+0xe5e>
341876d0:	6863      	ldr	r3, [r4, #4]
341876d2:	f013 0308 	ands.w	r3, r3, #8
341876d6:	f000 82d0 	beq.w	34187c7a <HAL_RCCEx_GetPeriphCLKFreq+0xe5a>
341876da:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
341876dc:	4858      	ldr	r0, [pc, #352]	@ (34187840 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
341876de:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341876e2:	40d8      	lsrs	r0, r3
341876e4:	bd10      	pop	{r4, pc}
341876e6:	f1b3 7f40 	cmp.w	r3, #50331648	@ 0x3000000
341876ea:	f040 8291 	bne.w	34187c10 <HAL_RCCEx_GetPeriphCLKFreq+0xdf0>
341876ee:	4a42      	ldr	r2, [pc, #264]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341876f0:	6853      	ldr	r3, [r2, #4]
341876f2:	f013 0308 	ands.w	r3, r3, #8
341876f6:	f000 8289 	beq.w	34187c0c <HAL_RCCEx_GetPeriphCLKFreq+0xdec>
341876fa:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341876fc:	4850      	ldr	r0, [pc, #320]	@ (34187840 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
341876fe:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187702:	40d8      	lsrs	r0, r3
34187704:	bd10      	pop	{r4, pc}
34187706:	2b30      	cmp	r3, #48	@ 0x30
34187708:	f040 8293 	bne.w	34187c32 <HAL_RCCEx_GetPeriphCLKFreq+0xe12>
3418770c:	4a3a      	ldr	r2, [pc, #232]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418770e:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187712:	f013 0308 	ands.w	r3, r3, #8
34187716:	f000 828a 	beq.w	34187c2e <HAL_RCCEx_GetPeriphCLKFreq+0xe0e>
3418771a:	f8d2 00d0 	ldr.w	r0, [r2, #208]	@ 0xd0
3418771e:	f8d2 30d0 	ldr.w	r3, [r2, #208]	@ 0xd0
34187722:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187726:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418772a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418772e:	f100 0401 	add.w	r4, r0, #1
34187732:	f000 832d 	beq.w	34187d90 <HAL_RCCEx_GetPeriphCLKFreq+0xf70>
34187736:	f200 82d3 	bhi.w	34187ce0 <HAL_RCCEx_GetPeriphCLKFreq+0xec0>
3418773a:	2b00      	cmp	r3, #0
3418773c:	f000 8348 	beq.w	34187dd0 <HAL_RCCEx_GetPeriphCLKFreq+0xfb0>
34187740:	f7fd ffb0 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34187744:	fbb0 f0f4 	udiv	r0, r0, r4
34187748:	bd10      	pop	{r4, pc}
3418774a:	2b30      	cmp	r3, #48	@ 0x30
3418774c:	f040 8269 	bne.w	34187c22 <HAL_RCCEx_GetPeriphCLKFreq+0xe02>
34187750:	4a29      	ldr	r2, [pc, #164]	@ (341877f8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187752:	6853      	ldr	r3, [r2, #4]
34187754:	f013 0308 	ands.w	r3, r3, #8
34187758:	f000 8261 	beq.w	34187c1e <HAL_RCCEx_GetPeriphCLKFreq+0xdfe>
3418775c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418775e:	4838      	ldr	r0, [pc, #224]	@ (34187840 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34187760:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187764:	40d8      	lsrs	r0, r3
34187766:	bd10      	pop	{r4, pc}
34187768:	f5b3 5f40 	cmp.w	r3, #12288	@ 0x3000
3418776c:	f040 825d 	bne.w	34187c2a <HAL_RCCEx_GetPeriphCLKFreq+0xe0a>
34187770:	6863      	ldr	r3, [r4, #4]
34187772:	f013 0310 	ands.w	r3, r3, #16
34187776:	f040 8256 	bne.w	34187c26 <HAL_RCCEx_GetPeriphCLKFreq+0xe06>
3418777a:	4618      	mov	r0, r3
3418777c:	bd10      	pop	{r4, pc}
3418777e:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34187782:	f040 8241 	bne.w	34187c08 <HAL_RCCEx_GetPeriphCLKFreq+0xde8>
34187786:	6863      	ldr	r3, [r4, #4]
34187788:	f013 0308 	ands.w	r3, r3, #8
3418778c:	f000 823a 	beq.w	34187c04 <HAL_RCCEx_GetPeriphCLKFreq+0xde4>
34187790:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34187792:	482b      	ldr	r0, [pc, #172]	@ (34187840 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34187794:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187798:	40d8      	lsrs	r0, r3
3418779a:	bd10      	pop	{r4, pc}
3418779c:	6860      	ldr	r0, [r4, #4]
3418779e:	f010 0010 	ands.w	r0, r0, #16
341877a2:	bf18      	it	ne
341877a4:	481e      	ldrne	r0, [pc, #120]	@ (34187820 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
341877a6:	e72e      	b.n	34187606 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
341877a8:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341877ac:	f410 5080 	ands.w	r0, r0, #4096	@ 0x1000
341877b0:	f43f af29 	beq.w	34187606 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
341877b4:	f8d4 00f4 	ldr.w	r0, [r4, #244]	@ 0xf4
341877b8:	f8d4 30f4 	ldr.w	r3, [r4, #244]	@ 0xf4
341877bc:	f3c0 4007 	ubfx	r0, r0, #16, #8
341877c0:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341877c4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341877c8:	f100 0401 	add.w	r4, r0, #1
341877cc:	f000 82b8 	beq.w	34187d40 <HAL_RCCEx_GetPeriphCLKFreq+0xf20>
341877d0:	f200 8259 	bhi.w	34187c86 <HAL_RCCEx_GetPeriphCLKFreq+0xe66>
341877d4:	2b00      	cmp	r3, #0
341877d6:	f000 82ae 	beq.w	34187d36 <HAL_RCCEx_GetPeriphCLKFreq+0xf16>
341877da:	f7fd ff63 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
341877de:	fbb0 f0f4 	udiv	r0, r0, r4
341877e2:	e710      	b.n	34187606 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
341877e4:	f7fe f98c 	bl	34185b00 <RCCEx_GetCLKPCLKFreq.constprop.0>
341877e8:	e70d      	b.n	34187606 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
341877ea:	bf00      	nop
341877ec:	0700102c 	.word	0x0700102c
341877f0:	07001030 	.word	0x07001030
341877f4:	03000414 	.word	0x03000414
341877f8:	56028000 	.word	0x56028000
341877fc:	07000420 	.word	0x07000420
34187800:	0700000c 	.word	0x0700000c
34187804:	0700040c 	.word	0x0700040c
34187808:	07000034 	.word	0x07000034
3418780c:	07000030 	.word	0x07000030
34187810:	0700080c 	.word	0x0700080c
34187814:	07000830 	.word	0x07000830
34187818:	07000820 	.word	0x07000820
3418781c:	0700100c 	.word	0x0700100c
34187820:	02dc6c00 	.word	0x02dc6c00
34187824:	03000014 	.word	0x03000014
34187828:	07001020 	.word	0x07001020
3418782c:	07001818 	.word	0x07001818
34187830:	07001c30 	.word	0x07001c30
34187834:	0700142c 	.word	0x0700142c
34187838:	07000430 	.word	0x07000430
3418783c:	07000434 	.word	0x07000434
34187840:	03d09000 	.word	0x03d09000
34187844:	6860      	ldr	r0, [r4, #4]
34187846:	f010 0010 	ands.w	r0, r0, #16
3418784a:	f43f ab72 	beq.w	34186f32 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418784e:	48d1      	ldr	r0, [pc, #836]	@ (34187b94 <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34187850:	bd10      	pop	{r4, pc}
34187852:	2000      	movs	r0, #0
34187854:	bd10      	pop	{r4, pc}
34187856:	4ad0      	ldr	r2, [pc, #832]	@ (34187b98 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187858:	6850      	ldr	r0, [r2, #4]
3418785a:	f010 0010 	ands.w	r0, r0, #16
3418785e:	f43f ab68 	beq.w	34186f32 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187862:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
34187866:	48cb      	ldr	r0, [pc, #812]	@ (34187b94 <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34187868:	f3c3 3305 	ubfx	r3, r3, #12, #6
3418786c:	3301      	adds	r3, #1
3418786e:	fbb0 f0f3 	udiv	r0, r0, r3
34187872:	bd10      	pop	{r4, pc}
34187874:	4bc8      	ldr	r3, [pc, #800]	@ (34187b98 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187876:	685b      	ldr	r3, [r3, #4]
34187878:	f013 0f01 	tst.w	r3, #1
3418787c:	bf14      	ite	ne
3418787e:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
34187882:	2000      	moveq	r0, #0
34187884:	bd10      	pop	{r4, pc}
34187886:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
3418788a:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
3418788e:	f43f ab50 	beq.w	34186f32 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187892:	f8d4 010c 	ldr.w	r0, [r4, #268]	@ 0x10c
34187896:	f8d4 310c 	ldr.w	r3, [r4, #268]	@ 0x10c
3418789a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418789e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341878a2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341878a6:	f100 0401 	add.w	r4, r0, #1
341878aa:	f000 823f 	beq.w	34187d2c <HAL_RCCEx_GetPeriphCLKFreq+0xf0c>
341878ae:	f200 81f3 	bhi.w	34187c98 <HAL_RCCEx_GetPeriphCLKFreq+0xe78>
341878b2:	2b00      	cmp	r3, #0
341878b4:	f000 8249 	beq.w	34187d4a <HAL_RCCEx_GetPeriphCLKFreq+0xf2a>
341878b8:	f7fd fef4 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
341878bc:	fbb0 f0f4 	udiv	r0, r0, r4
341878c0:	bd10      	pop	{r4, pc}
341878c2:	4ab5      	ldr	r2, [pc, #724]	@ (34187b98 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341878c4:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341878c8:	f413 4300 	ands.w	r3, r3, #32768	@ 0x8000
341878cc:	f000 8196 	beq.w	34187bfc <HAL_RCCEx_GetPeriphCLKFreq+0xddc>
341878d0:	f8d2 0100 	ldr.w	r0, [r2, #256]	@ 0x100
341878d4:	f8d2 3100 	ldr.w	r3, [r2, #256]	@ 0x100
341878d8:	f3c0 4007 	ubfx	r0, r0, #16, #8
341878dc:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341878e0:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341878e4:	f100 0401 	add.w	r4, r0, #1
341878e8:	f000 8239 	beq.w	34187d5e <HAL_RCCEx_GetPeriphCLKFreq+0xf3e>
341878ec:	f200 81dd 	bhi.w	34187caa <HAL_RCCEx_GetPeriphCLKFreq+0xe8a>
341878f0:	2b00      	cmp	r3, #0
341878f2:	f000 8243 	beq.w	34187d7c <HAL_RCCEx_GetPeriphCLKFreq+0xf5c>
341878f6:	f7fd fed5 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
341878fa:	fbb0 f0f4 	udiv	r0, r0, r4
341878fe:	bd10      	pop	{r4, pc}
34187900:	4aa5      	ldr	r2, [pc, #660]	@ (34187b98 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187902:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187906:	f013 0304 	ands.w	r3, r3, #4
3418790a:	f000 8179 	beq.w	34187c00 <HAL_RCCEx_GetPeriphCLKFreq+0xde0>
3418790e:	f8d2 00cc 	ldr.w	r0, [r2, #204]	@ 0xcc
34187912:	f8d2 30cc 	ldr.w	r3, [r2, #204]	@ 0xcc
34187916:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418791a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418791e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187922:	f100 0401 	add.w	r4, r0, #1
34187926:	f000 821f 	beq.w	34187d68 <HAL_RCCEx_GetPeriphCLKFreq+0xf48>
3418792a:	f200 81f4 	bhi.w	34187d16 <HAL_RCCEx_GetPeriphCLKFreq+0xef6>
3418792e:	2b00      	cmp	r3, #0
34187930:	f000 8253 	beq.w	34187dda <HAL_RCCEx_GetPeriphCLKFreq+0xfba>
34187934:	f7fd feb6 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34187938:	fbb0 f0f4 	udiv	r0, r0, r4
3418793c:	bd10      	pop	{r4, pc}
3418793e:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187942:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34187946:	f000 8176 	beq.w	34187c36 <HAL_RCCEx_GetPeriphCLKFreq+0xe16>
3418794a:	f8d4 00f0 	ldr.w	r0, [r4, #240]	@ 0xf0
3418794e:	f8d4 30f0 	ldr.w	r3, [r4, #240]	@ 0xf0
34187952:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187956:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418795a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418795e:	f100 0401 	add.w	r4, r0, #1
34187962:	f000 81f7 	beq.w	34187d54 <HAL_RCCEx_GetPeriphCLKFreq+0xf34>
34187966:	f200 81a9 	bhi.w	34187cbc <HAL_RCCEx_GetPeriphCLKFreq+0xe9c>
3418796a:	2b00      	cmp	r3, #0
3418796c:	f000 820b 	beq.w	34187d86 <HAL_RCCEx_GetPeriphCLKFreq+0xf66>
34187970:	f7fd fe98 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34187974:	fbb0 f0f4 	udiv	r0, r0, r4
34187978:	bd10      	pop	{r4, pc}
3418797a:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
3418797e:	f413 3380 	ands.w	r3, r3, #65536	@ 0x10000
34187982:	f000 8139 	beq.w	34187bf8 <HAL_RCCEx_GetPeriphCLKFreq+0xdd8>
34187986:	f8d4 0104 	ldr.w	r0, [r4, #260]	@ 0x104
3418798a:	f8d4 3104 	ldr.w	r3, [r4, #260]	@ 0x104
3418798e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187992:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187996:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418799a:	f100 0401 	add.w	r4, r0, #1
3418799e:	f000 820d 	beq.w	34187dbc <HAL_RCCEx_GetPeriphCLKFreq+0xf9c>
341879a2:	f200 8194 	bhi.w	34187cce <HAL_RCCEx_GetPeriphCLKFreq+0xeae>
341879a6:	2b00      	cmp	r3, #0
341879a8:	f000 820d 	beq.w	34187dc6 <HAL_RCCEx_GetPeriphCLKFreq+0xfa6>
341879ac:	f7fd fe7a 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
341879b0:	fbb0 f0f4 	udiv	r0, r0, r4
341879b4:	bd10      	pop	{r4, pc}
341879b6:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341879ba:	f413 2300 	ands.w	r3, r3, #524288	@ 0x80000
341879be:	f000 813c 	beq.w	34187c3a <HAL_RCCEx_GetPeriphCLKFreq+0xe1a>
341879c2:	f8d2 0110 	ldr.w	r0, [r2, #272]	@ 0x110
341879c6:	f8d2 3110 	ldr.w	r3, [r2, #272]	@ 0x110
341879ca:	f3c0 4007 	ubfx	r0, r0, #16, #8
341879ce:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341879d2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341879d6:	f100 0401 	add.w	r4, r0, #1
341879da:	f000 81de 	beq.w	34187d9a <HAL_RCCEx_GetPeriphCLKFreq+0xf7a>
341879de:	f200 8191 	bhi.w	34187d04 <HAL_RCCEx_GetPeriphCLKFreq+0xee4>
341879e2:	2b00      	cmp	r3, #0
341879e4:	f000 81c5 	beq.w	34187d72 <HAL_RCCEx_GetPeriphCLKFreq+0xf52>
341879e8:	f7fd fe5c 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
341879ec:	fbb0 f0f4 	udiv	r0, r0, r4
341879f0:	bd10      	pop	{r4, pc}
341879f2:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
341879f6:	f040 8144 	bne.w	34187c82 <HAL_RCCEx_GetPeriphCLKFreq+0xe62>
341879fa:	f7fd ffc7 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
341879fe:	fbb0 f0f4 	udiv	r0, r0, r4
34187a02:	bd10      	pop	{r4, pc}
34187a04:	2b30      	cmp	r3, #48	@ 0x30
34187a06:	f040 811a 	bne.w	34187c3e <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34187a0a:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34187a0e:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34187a12:	f43f ad2f 	beq.w	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187a16:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
34187a1a:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
34187a1e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187a22:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187a26:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187a2a:	f100 0401 	add.w	r4, r0, #1
34187a2e:	f000 81bf 	beq.w	34187db0 <HAL_RCCEx_GetPeriphCLKFreq+0xf90>
34187a32:	f200 815e 	bhi.w	34187cf2 <HAL_RCCEx_GetPeriphCLKFreq+0xed2>
34187a36:	2b00      	cmp	r3, #0
34187a38:	f000 81b4 	beq.w	34187da4 <HAL_RCCEx_GetPeriphCLKFreq+0xf84>
34187a3c:	f7fd fe32 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34187a40:	fbb0 f0f4 	udiv	r0, r0, r4
34187a44:	e516      	b.n	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187a46:	f5b3 3f40 	cmp.w	r3, #196608	@ 0x30000
34187a4a:	f040 816d 	bne.w	34187d28 <HAL_RCCEx_GetPeriphCLKFreq+0xf08>
34187a4e:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187a52:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34187a56:	f000 810c 	beq.w	34187c72 <HAL_RCCEx_GetPeriphCLKFreq+0xe52>
34187a5a:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
34187a5e:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
34187a62:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187a66:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187a6a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187a6e:	f100 0401 	add.w	r4, r0, #1
34187a72:	f000 820c 	beq.w	34187e8e <HAL_RCCEx_GetPeriphCLKFreq+0x106e>
34187a76:	f200 81bd 	bhi.w	34187df4 <HAL_RCCEx_GetPeriphCLKFreq+0xfd4>
34187a7a:	2b00      	cmp	r3, #0
34187a7c:	f000 81e4 	beq.w	34187e48 <HAL_RCCEx_GetPeriphCLKFreq+0x1028>
34187a80:	f7fd fe10 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34187a84:	fbb0 f0f4 	udiv	r0, r0, r4
34187a88:	bd10      	pop	{r4, pc}
34187a8a:	4844      	ldr	r0, [pc, #272]	@ (34187b9c <HAL_RCCEx_GetPeriphCLKFreq+0xd7c>)
34187a8c:	4770      	bx	lr
34187a8e:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187a92:	f413 5300 	ands.w	r3, r3, #8192	@ 0x2000
34187a96:	f000 80dc 	beq.w	34187c52 <HAL_RCCEx_GetPeriphCLKFreq+0xe32>
34187a9a:	f8d2 00f8 	ldr.w	r0, [r2, #248]	@ 0xf8
34187a9e:	f8d2 30f8 	ldr.w	r3, [r2, #248]	@ 0xf8
34187aa2:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187aa6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187aaa:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187aae:	f100 0401 	add.w	r4, r0, #1
34187ab2:	f000 81e3 	beq.w	34187e7c <HAL_RCCEx_GetPeriphCLKFreq+0x105c>
34187ab6:	f200 81a5 	bhi.w	34187e04 <HAL_RCCEx_GetPeriphCLKFreq+0xfe4>
34187aba:	2b00      	cmp	r3, #0
34187abc:	f000 8200 	beq.w	34187ec0 <HAL_RCCEx_GetPeriphCLKFreq+0x10a0>
34187ac0:	f7fd fdf0 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34187ac4:	fbb0 f0f4 	udiv	r0, r0, r4
34187ac8:	bd10      	pop	{r4, pc}
34187aca:	6853      	ldr	r3, [r2, #4]
34187acc:	0718      	lsls	r0, r3, #28
34187ace:	f140 80c2 	bpl.w	34187c56 <HAL_RCCEx_GetPeriphCLKFreq+0xe36>
34187ad2:	4b31      	ldr	r3, [pc, #196]	@ (34187b98 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187ad4:	4832      	ldr	r0, [pc, #200]	@ (34187ba0 <HAL_RCCEx_GetPeriphCLKFreq+0xd80>)
34187ad6:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34187ad8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187adc:	40d8      	lsrs	r0, r3
34187ade:	bd10      	pop	{r4, pc}
34187ae0:	6853      	ldr	r3, [r2, #4]
34187ae2:	f013 0304 	ands.w	r3, r3, #4
34187ae6:	f040 80be 	bne.w	34187c66 <HAL_RCCEx_GetPeriphCLKFreq+0xe46>
34187aea:	4618      	mov	r0, r3
34187aec:	bd10      	pop	{r4, pc}
34187aee:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187af2:	05dc      	lsls	r4, r3, #23
34187af4:	f140 80a5 	bpl.w	34187c42 <HAL_RCCEx_GetPeriphCLKFreq+0xe22>
34187af8:	4b27      	ldr	r3, [pc, #156]	@ (34187b98 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187afa:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34187afe:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34187b02:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187b06:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187b0a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187b0e:	f100 0401 	add.w	r4, r0, #1
34187b12:	f000 81c1 	beq.w	34187e98 <HAL_RCCEx_GetPeriphCLKFreq+0x1078>
34187b16:	f200 8185 	bhi.w	34187e24 <HAL_RCCEx_GetPeriphCLKFreq+0x1004>
34187b1a:	2b00      	cmp	r3, #0
34187b1c:	f000 81d5 	beq.w	34187eca <HAL_RCCEx_GetPeriphCLKFreq+0x10aa>
34187b20:	f7fd fdc0 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34187b24:	fbb0 f0f4 	udiv	r0, r0, r4
34187b28:	bd10      	pop	{r4, pc}
34187b2a:	6860      	ldr	r0, [r4, #4]
34187b2c:	f010 0004 	ands.w	r0, r0, #4
34187b30:	f43f aca0 	beq.w	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187b34:	481b      	ldr	r0, [pc, #108]	@ (34187ba4 <HAL_RCCEx_GetPeriphCLKFreq+0xd84>)
34187b36:	e49d      	b.n	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187b38:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187b3c:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
34187b40:	f000 8095 	beq.w	34187c6e <HAL_RCCEx_GetPeriphCLKFreq+0xe4e>
34187b44:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
34187b48:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
34187b4c:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187b50:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187b54:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187b58:	f100 0401 	add.w	r4, r0, #1
34187b5c:	f000 8180 	beq.w	34187e60 <HAL_RCCEx_GetPeriphCLKFreq+0x1040>
34187b60:	f200 8140 	bhi.w	34187de4 <HAL_RCCEx_GetPeriphCLKFreq+0xfc4>
34187b64:	2b00      	cmp	r3, #0
34187b66:	f000 8176 	beq.w	34187e56 <HAL_RCCEx_GetPeriphCLKFreq+0x1036>
34187b6a:	f7fd fd9b 	bl	341856a4 <HAL_RCCEx_GetPLL2CLKFreq>
34187b6e:	fbb0 f0f4 	udiv	r0, r0, r4
34187b72:	bd10      	pop	{r4, pc}
34187b74:	f7fb fc58 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34187b78:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187b7a:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187b7e:	40d8      	lsrs	r0, r3
34187b80:	e478      	b.n	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187b82:	4809      	ldr	r0, [pc, #36]	@ (34187ba8 <HAL_RCCEx_GetPeriphCLKFreq+0xd88>)
34187b84:	e476      	b.n	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187b86:	f7fb fc4f 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34187b8a:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187b8c:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187b90:	40d8      	lsrs	r0, r3
34187b92:	e46f      	b.n	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187b94:	02dc6c00 	.word	0x02dc6c00
34187b98:	56028000 	.word	0x56028000
34187b9c:	016e3600 	.word	0x016e3600
34187ba0:	03d09000 	.word	0x03d09000
34187ba4:	003d0900 	.word	0x003d0900
34187ba8:	00bb8000 	.word	0x00bb8000
34187bac:	6863      	ldr	r3, [r4, #4]
34187bae:	f013 0304 	ands.w	r3, r3, #4
34187bb2:	d160      	bne.n	34187c76 <HAL_RCCEx_GetPeriphCLKFreq+0xe56>
34187bb4:	4618      	mov	r0, r3
34187bb6:	bd10      	pop	{r4, pc}
34187bb8:	f7fb fc36 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34187bbc:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187bbe:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187bc2:	40d8      	lsrs	r0, r3
34187bc4:	bd10      	pop	{r4, pc}
34187bc6:	f7fb fc2f 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34187bca:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187bcc:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187bd0:	40d8      	lsrs	r0, r3
34187bd2:	bd10      	pop	{r4, pc}
34187bd4:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34187bd8:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34187bdc:	f43f ac4a 	beq.w	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187be0:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
34187be4:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
34187be8:	e719      	b.n	34187a1e <HAL_RCCEx_GetPeriphCLKFreq+0xbfe>
34187bea:	48c7      	ldr	r0, [pc, #796]	@ (34187f08 <HAL_RCCEx_GetPeriphCLKFreq+0x10e8>)
34187bec:	bd10      	pop	{r4, pc}
34187bee:	f7fd fc9f 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187bf2:	fbb0 f0f4 	udiv	r0, r0, r4
34187bf6:	bd10      	pop	{r4, pc}
34187bf8:	4618      	mov	r0, r3
34187bfa:	bd10      	pop	{r4, pc}
34187bfc:	4618      	mov	r0, r3
34187bfe:	bd10      	pop	{r4, pc}
34187c00:	4618      	mov	r0, r3
34187c02:	bd10      	pop	{r4, pc}
34187c04:	4618      	mov	r0, r3
34187c06:	bd10      	pop	{r4, pc}
34187c08:	2000      	movs	r0, #0
34187c0a:	bd10      	pop	{r4, pc}
34187c0c:	4618      	mov	r0, r3
34187c0e:	bd10      	pop	{r4, pc}
34187c10:	2000      	movs	r0, #0
34187c12:	bd10      	pop	{r4, pc}
34187c14:	f7fd fe00 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187c18:	fbb0 f0f4 	udiv	r0, r0, r4
34187c1c:	bd10      	pop	{r4, pc}
34187c1e:	4618      	mov	r0, r3
34187c20:	bd10      	pop	{r4, pc}
34187c22:	2000      	movs	r0, #0
34187c24:	bd10      	pop	{r4, pc}
34187c26:	48b9      	ldr	r0, [pc, #740]	@ (34187f0c <HAL_RCCEx_GetPeriphCLKFreq+0x10ec>)
34187c28:	bd10      	pop	{r4, pc}
34187c2a:	2000      	movs	r0, #0
34187c2c:	bd10      	pop	{r4, pc}
34187c2e:	4618      	mov	r0, r3
34187c30:	bd10      	pop	{r4, pc}
34187c32:	2000      	movs	r0, #0
34187c34:	bd10      	pop	{r4, pc}
34187c36:	4618      	mov	r0, r3
34187c38:	bd10      	pop	{r4, pc}
34187c3a:	4618      	mov	r0, r3
34187c3c:	bd10      	pop	{r4, pc}
34187c3e:	2000      	movs	r0, #0
34187c40:	e418      	b.n	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187c42:	2000      	movs	r0, #0
34187c44:	bd10      	pop	{r4, pc}
34187c46:	4618      	mov	r0, r3
34187c48:	bd10      	pop	{r4, pc}
34187c4a:	4618      	mov	r0, r3
34187c4c:	bd10      	pop	{r4, pc}
34187c4e:	2000      	movs	r0, #0
34187c50:	bd10      	pop	{r4, pc}
34187c52:	4618      	mov	r0, r3
34187c54:	bd10      	pop	{r4, pc}
34187c56:	2000      	movs	r0, #0
34187c58:	bd10      	pop	{r4, pc}
34187c5a:	2000      	movs	r0, #0
34187c5c:	bd10      	pop	{r4, pc}
34187c5e:	4618      	mov	r0, r3
34187c60:	bd10      	pop	{r4, pc}
34187c62:	2000      	movs	r0, #0
34187c64:	bd10      	pop	{r4, pc}
34187c66:	48aa      	ldr	r0, [pc, #680]	@ (34187f10 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187c68:	bd10      	pop	{r4, pc}
34187c6a:	48a9      	ldr	r0, [pc, #676]	@ (34187f10 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187c6c:	bd10      	pop	{r4, pc}
34187c6e:	4618      	mov	r0, r3
34187c70:	bd10      	pop	{r4, pc}
34187c72:	4618      	mov	r0, r3
34187c74:	bd10      	pop	{r4, pc}
34187c76:	48a6      	ldr	r0, [pc, #664]	@ (34187f10 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187c78:	bd10      	pop	{r4, pc}
34187c7a:	4618      	mov	r0, r3
34187c7c:	bd10      	pop	{r4, pc}
34187c7e:	2000      	movs	r0, #0
34187c80:	bd10      	pop	{r4, pc}
34187c82:	2000      	movs	r0, #0
34187c84:	bd10      	pop	{r4, pc}
34187c86:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187c8a:	f040 8114 	bne.w	34187eb6 <HAL_RCCEx_GetPeriphCLKFreq+0x1096>
34187c8e:	f7fd fe7d 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187c92:	fbb0 f0f4 	udiv	r0, r0, r4
34187c96:	e4b6      	b.n	34187606 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187c98:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187c9c:	f040 810e 	bne.w	34187ebc <HAL_RCCEx_GetPeriphCLKFreq+0x109c>
34187ca0:	f7fd fe74 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187ca4:	fbb0 f0f4 	udiv	r0, r0, r4
34187ca8:	bd10      	pop	{r4, pc}
34187caa:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187cae:	f040 80ea 	bne.w	34187e86 <HAL_RCCEx_GetPeriphCLKFreq+0x1066>
34187cb2:	f7fd fe6b 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187cb6:	fbb0 f0f4 	udiv	r0, r0, r4
34187cba:	bd10      	pop	{r4, pc}
34187cbc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187cc0:	f040 80c0 	bne.w	34187e44 <HAL_RCCEx_GetPeriphCLKFreq+0x1024>
34187cc4:	f7fd fe62 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187cc8:	fbb0 f0f4 	udiv	r0, r0, r4
34187ccc:	bd10      	pop	{r4, pc}
34187cce:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187cd2:	f040 80da 	bne.w	34187e8a <HAL_RCCEx_GetPeriphCLKFreq+0x106a>
34187cd6:	f7fd fe59 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187cda:	fbb0 f0f4 	udiv	r0, r0, r4
34187cde:	bd10      	pop	{r4, pc}
34187ce0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187ce4:	f040 80c8 	bne.w	34187e78 <HAL_RCCEx_GetPeriphCLKFreq+0x1058>
34187ce8:	f7fd fe50 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187cec:	fbb0 f0f4 	udiv	r0, r0, r4
34187cf0:	bd10      	pop	{r4, pc}
34187cf2:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187cf6:	d1a2      	bne.n	34187c3e <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34187cf8:	f7fd fe48 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187cfc:	fbb0 f0f4 	udiv	r0, r0, r4
34187d00:	f7ff bbb8 	b.w	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187d04:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187d08:	f040 80a3 	bne.w	34187e52 <HAL_RCCEx_GetPeriphCLKFreq+0x1032>
34187d0c:	f7fd fe3e 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187d10:	fbb0 f0f4 	udiv	r0, r0, r4
34187d14:	bd10      	pop	{r4, pc}
34187d16:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187d1a:	f040 80ab 	bne.w	34187e74 <HAL_RCCEx_GetPeriphCLKFreq+0x1054>
34187d1e:	f7fd fe35 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187d22:	fbb0 f0f4 	udiv	r0, r0, r4
34187d26:	bd10      	pop	{r4, pc}
34187d28:	2000      	movs	r0, #0
34187d2a:	bd10      	pop	{r4, pc}
34187d2c:	f7fd fd74 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187d30:	fbb0 f0f4 	udiv	r0, r0, r4
34187d34:	bd10      	pop	{r4, pc}
34187d36:	f7fd fbfb 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187d3a:	fbb0 f0f4 	udiv	r0, r0, r4
34187d3e:	e462      	b.n	34187606 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187d40:	f7fd fd6a 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187d44:	fbb0 f0f4 	udiv	r0, r0, r4
34187d48:	e45d      	b.n	34187606 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187d4a:	f7fd fbf1 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187d4e:	fbb0 f0f4 	udiv	r0, r0, r4
34187d52:	bd10      	pop	{r4, pc}
34187d54:	f7fd fd60 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187d58:	fbb0 f0f4 	udiv	r0, r0, r4
34187d5c:	bd10      	pop	{r4, pc}
34187d5e:	f7fd fd5b 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187d62:	fbb0 f0f4 	udiv	r0, r0, r4
34187d66:	bd10      	pop	{r4, pc}
34187d68:	f7fd fd56 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187d6c:	fbb0 f0f4 	udiv	r0, r0, r4
34187d70:	bd10      	pop	{r4, pc}
34187d72:	f7fd fbdd 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187d76:	fbb0 f0f4 	udiv	r0, r0, r4
34187d7a:	bd10      	pop	{r4, pc}
34187d7c:	f7fd fbd8 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187d80:	fbb0 f0f4 	udiv	r0, r0, r4
34187d84:	bd10      	pop	{r4, pc}
34187d86:	f7fd fbd3 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187d8a:	fbb0 f0f4 	udiv	r0, r0, r4
34187d8e:	bd10      	pop	{r4, pc}
34187d90:	f7fd fd42 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187d94:	fbb0 f0f4 	udiv	r0, r0, r4
34187d98:	bd10      	pop	{r4, pc}
34187d9a:	f7fd fd3d 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187d9e:	fbb0 f0f4 	udiv	r0, r0, r4
34187da2:	bd10      	pop	{r4, pc}
34187da4:	f7fd fbc4 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187da8:	fbb0 f0f4 	udiv	r0, r0, r4
34187dac:	f7ff bb62 	b.w	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187db0:	f7fd fd32 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187db4:	fbb0 f0f4 	udiv	r0, r0, r4
34187db8:	f7ff bb5c 	b.w	34187474 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187dbc:	f7fd fd2c 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187dc0:	fbb0 f0f4 	udiv	r0, r0, r4
34187dc4:	bd10      	pop	{r4, pc}
34187dc6:	f7fd fbb3 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187dca:	fbb0 f0f4 	udiv	r0, r0, r4
34187dce:	bd10      	pop	{r4, pc}
34187dd0:	f7fd fbae 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187dd4:	fbb0 f0f4 	udiv	r0, r0, r4
34187dd8:	bd10      	pop	{r4, pc}
34187dda:	f7fd fba9 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187dde:	fbb0 f0f4 	udiv	r0, r0, r4
34187de2:	bd10      	pop	{r4, pc}
34187de4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187de8:	d17f      	bne.n	34187eea <HAL_RCCEx_GetPeriphCLKFreq+0x10ca>
34187dea:	f7fd fdcf 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187dee:	fbb0 f0f4 	udiv	r0, r0, r4
34187df2:	bd10      	pop	{r4, pc}
34187df4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187df8:	d173      	bne.n	34187ee2 <HAL_RCCEx_GetPeriphCLKFreq+0x10c2>
34187dfa:	f7fd fdc7 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187dfe:	fbb0 f0f4 	udiv	r0, r0, r4
34187e02:	bd10      	pop	{r4, pc}
34187e04:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187e08:	d171      	bne.n	34187eee <HAL_RCCEx_GetPeriphCLKFreq+0x10ce>
34187e0a:	f7fd fdbf 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187e0e:	fbb0 f0f4 	udiv	r0, r0, r4
34187e12:	bd10      	pop	{r4, pc}
34187e14:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187e18:	d165      	bne.n	34187ee6 <HAL_RCCEx_GetPeriphCLKFreq+0x10c6>
34187e1a:	f7fd fdb7 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187e1e:	fbb0 f0f4 	udiv	r0, r0, r4
34187e22:	bd10      	pop	{r4, pc}
34187e24:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187e28:	d159      	bne.n	34187ede <HAL_RCCEx_GetPeriphCLKFreq+0x10be>
34187e2a:	f7fd fdaf 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187e2e:	fbb0 f0f4 	udiv	r0, r0, r4
34187e32:	bd10      	pop	{r4, pc}
34187e34:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187e38:	d15b      	bne.n	34187ef2 <HAL_RCCEx_GetPeriphCLKFreq+0x10d2>
34187e3a:	f7fd fda7 	bl	3418598c <HAL_RCCEx_GetPLL4CLKFreq>
34187e3e:	fbb0 f0f4 	udiv	r0, r0, r4
34187e42:	bd10      	pop	{r4, pc}
34187e44:	2000      	movs	r0, #0
34187e46:	bd10      	pop	{r4, pc}
34187e48:	f7fd fb72 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187e4c:	fbb0 f0f4 	udiv	r0, r0, r4
34187e50:	bd10      	pop	{r4, pc}
34187e52:	2000      	movs	r0, #0
34187e54:	bd10      	pop	{r4, pc}
34187e56:	f7fd fb6b 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187e5a:	fbb0 f0f4 	udiv	r0, r0, r4
34187e5e:	bd10      	pop	{r4, pc}
34187e60:	f7fd fcda 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187e64:	fbb0 f0f4 	udiv	r0, r0, r4
34187e68:	bd10      	pop	{r4, pc}
34187e6a:	f7fd fcd5 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187e6e:	fbb0 f0f4 	udiv	r0, r0, r4
34187e72:	bd10      	pop	{r4, pc}
34187e74:	2000      	movs	r0, #0
34187e76:	bd10      	pop	{r4, pc}
34187e78:	2000      	movs	r0, #0
34187e7a:	bd10      	pop	{r4, pc}
34187e7c:	f7fd fccc 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187e80:	fbb0 f0f4 	udiv	r0, r0, r4
34187e84:	bd10      	pop	{r4, pc}
34187e86:	2000      	movs	r0, #0
34187e88:	bd10      	pop	{r4, pc}
34187e8a:	2000      	movs	r0, #0
34187e8c:	bd10      	pop	{r4, pc}
34187e8e:	f7fd fcc3 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187e92:	fbb0 f0f4 	udiv	r0, r0, r4
34187e96:	bd10      	pop	{r4, pc}
34187e98:	f7fd fcbe 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187e9c:	fbb0 f0f4 	udiv	r0, r0, r4
34187ea0:	bd10      	pop	{r4, pc}
34187ea2:	f7fd fcb9 	bl	34185818 <HAL_RCCEx_GetPLL3CLKFreq>
34187ea6:	fbb0 f0f4 	udiv	r0, r0, r4
34187eaa:	bd10      	pop	{r4, pc}
34187eac:	f7fd fb40 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187eb0:	fbb0 f0f4 	udiv	r0, r0, r4
34187eb4:	bd10      	pop	{r4, pc}
34187eb6:	2000      	movs	r0, #0
34187eb8:	f7ff bba5 	b.w	34187606 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187ebc:	2000      	movs	r0, #0
34187ebe:	bd10      	pop	{r4, pc}
34187ec0:	f7fd fb36 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187ec4:	fbb0 f0f4 	udiv	r0, r0, r4
34187ec8:	bd10      	pop	{r4, pc}
34187eca:	f7fd fb31 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187ece:	fbb0 f0f4 	udiv	r0, r0, r4
34187ed2:	bd10      	pop	{r4, pc}
34187ed4:	f7fd fb2c 	bl	34185530 <HAL_RCCEx_GetPLL1CLKFreq>
34187ed8:	fbb0 f0f4 	udiv	r0, r0, r4
34187edc:	bd10      	pop	{r4, pc}
34187ede:	2000      	movs	r0, #0
34187ee0:	bd10      	pop	{r4, pc}
34187ee2:	2000      	movs	r0, #0
34187ee4:	bd10      	pop	{r4, pc}
34187ee6:	2000      	movs	r0, #0
34187ee8:	bd10      	pop	{r4, pc}
34187eea:	2000      	movs	r0, #0
34187eec:	bd10      	pop	{r4, pc}
34187eee:	2000      	movs	r0, #0
34187ef0:	bd10      	pop	{r4, pc}
34187ef2:	2000      	movs	r0, #0
34187ef4:	bd10      	pop	{r4, pc}
34187ef6:	f7fb fa97 	bl	34183428 <HAL_RCC_GetSysClockFreq>
34187efa:	4b06      	ldr	r3, [pc, #24]	@ (34187f14 <HAL_RCCEx_GetPeriphCLKFreq+0x10f4>)
34187efc:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187efe:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187f02:	40d8      	lsrs	r0, r3
34187f04:	bd10      	pop	{r4, pc}
34187f06:	bf00      	nop
34187f08:	00bb8000 	.word	0x00bb8000
34187f0c:	02dc6c00 	.word	0x02dc6c00
34187f10:	003d0900 	.word	0x003d0900
34187f14:	56028000 	.word	0x56028000

34187f18 <HAL_UART_Transmit>:
34187f18:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34187f1c:	4698      	mov	r8, r3
34187f1e:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
34187f22:	2b20      	cmp	r3, #32
34187f24:	d16d      	bne.n	34188002 <HAL_UART_Transmit+0xea>
34187f26:	460f      	mov	r7, r1
34187f28:	b109      	cbz	r1, 34187f2e <HAL_UART_Transmit+0x16>
34187f2a:	4616      	mov	r6, r2
34187f2c:	b912      	cbnz	r2, 34187f34 <HAL_UART_Transmit+0x1c>
34187f2e:	2001      	movs	r0, #1
34187f30:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34187f34:	2321      	movs	r3, #33	@ 0x21
34187f36:	f04f 0900 	mov.w	r9, #0
34187f3a:	4604      	mov	r4, r0
34187f3c:	f8c0 9090 	str.w	r9, [r0, #144]	@ 0x90
34187f40:	f8c0 3088 	str.w	r3, [r0, #136]	@ 0x88
34187f44:	f7fa f80c 	bl	34181f60 <HAL_GetTick>
34187f48:	68a3      	ldr	r3, [r4, #8]
34187f4a:	f8a4 6054 	strh.w	r6, [r4, #84]	@ 0x54
34187f4e:	f5b3 5f80 	cmp.w	r3, #4096	@ 0x1000
34187f52:	f8a4 6056 	strh.w	r6, [r4, #86]	@ 0x56
34187f56:	4605      	mov	r5, r0
34187f58:	464e      	mov	r6, r9
34187f5a:	d055      	beq.n	34188008 <HAL_UART_Transmit+0xf0>
34187f5c:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187f60:	6823      	ldr	r3, [r4, #0]
34187f62:	b292      	uxth	r2, r2
34187f64:	b342      	cbz	r2, 34187fb8 <HAL_UART_Transmit+0xa0>
34187f66:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34187f6a:	d03d      	beq.n	34187fe8 <HAL_UART_Transmit+0xd0>
34187f6c:	f1b8 0f00 	cmp.w	r8, #0
34187f70:	d057      	beq.n	34188022 <HAL_UART_Transmit+0x10a>
34187f72:	69da      	ldr	r2, [r3, #28]
34187f74:	0612      	lsls	r2, r2, #24
34187f76:	d409      	bmi.n	34187f8c <HAL_UART_Transmit+0x74>
34187f78:	f7f9 fff2 	bl	34181f60 <HAL_GetTick>
34187f7c:	1b40      	subs	r0, r0, r5
34187f7e:	4580      	cmp	r8, r0
34187f80:	d354      	bcc.n	3418802c <HAL_UART_Transmit+0x114>
34187f82:	6823      	ldr	r3, [r4, #0]
34187f84:	681a      	ldr	r2, [r3, #0]
34187f86:	69da      	ldr	r2, [r3, #28]
34187f88:	0612      	lsls	r2, r2, #24
34187f8a:	d5f5      	bpl.n	34187f78 <HAL_UART_Transmit+0x60>
34187f8c:	2f00      	cmp	r7, #0
34187f8e:	d032      	beq.n	34187ff6 <HAL_UART_Transmit+0xde>
34187f90:	f817 2b01 	ldrb.w	r2, [r7], #1
34187f94:	629a      	str	r2, [r3, #40]	@ 0x28
34187f96:	f8d4 2088 	ldr.w	r2, [r4, #136]	@ 0x88
34187f9a:	f002 0221 	and.w	r2, r2, #33	@ 0x21
34187f9e:	2a21      	cmp	r2, #33	@ 0x21
34187fa0:	d1c5      	bne.n	34187f2e <HAL_UART_Transmit+0x16>
34187fa2:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187fa6:	3a01      	subs	r2, #1
34187fa8:	b292      	uxth	r2, r2
34187faa:	f8a4 2056 	strh.w	r2, [r4, #86]	@ 0x56
34187fae:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187fb2:	b292      	uxth	r2, r2
34187fb4:	2a00      	cmp	r2, #0
34187fb6:	d1d6      	bne.n	34187f66 <HAL_UART_Transmit+0x4e>
34187fb8:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34187fbc:	d02a      	beq.n	34188014 <HAL_UART_Transmit+0xfc>
34187fbe:	f1b8 0f00 	cmp.w	r8, #0
34187fc2:	d039      	beq.n	34188038 <HAL_UART_Transmit+0x120>
34187fc4:	69db      	ldr	r3, [r3, #28]
34187fc6:	0659      	lsls	r1, r3, #25
34187fc8:	d409      	bmi.n	34187fde <HAL_UART_Transmit+0xc6>
34187fca:	f7f9 ffc9 	bl	34181f60 <HAL_GetTick>
34187fce:	1b43      	subs	r3, r0, r5
34187fd0:	4598      	cmp	r8, r3
34187fd2:	d32b      	bcc.n	3418802c <HAL_UART_Transmit+0x114>
34187fd4:	6823      	ldr	r3, [r4, #0]
34187fd6:	681a      	ldr	r2, [r3, #0]
34187fd8:	69db      	ldr	r3, [r3, #28]
34187fda:	0659      	lsls	r1, r3, #25
34187fdc:	d5f5      	bpl.n	34187fca <HAL_UART_Transmit+0xb2>
34187fde:	2320      	movs	r3, #32
34187fe0:	2000      	movs	r0, #0
34187fe2:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34187fe6:	e7a3      	b.n	34187f30 <HAL_UART_Transmit+0x18>
34187fe8:	69da      	ldr	r2, [r3, #28]
34187fea:	0610      	lsls	r0, r2, #24
34187fec:	d4ce      	bmi.n	34187f8c <HAL_UART_Transmit+0x74>
34187fee:	69da      	ldr	r2, [r3, #28]
34187ff0:	0610      	lsls	r0, r2, #24
34187ff2:	d5f9      	bpl.n	34187fe8 <HAL_UART_Transmit+0xd0>
34187ff4:	e7ca      	b.n	34187f8c <HAL_UART_Transmit+0x74>
34187ff6:	f836 2b02 	ldrh.w	r2, [r6], #2
34187ffa:	f3c2 0208 	ubfx	r2, r2, #0, #9
34187ffe:	629a      	str	r2, [r3, #40]	@ 0x28
34188000:	e7c9      	b.n	34187f96 <HAL_UART_Transmit+0x7e>
34188002:	2002      	movs	r0, #2
34188004:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34188008:	6923      	ldr	r3, [r4, #16]
3418800a:	2b00      	cmp	r3, #0
3418800c:	d1a6      	bne.n	34187f5c <HAL_UART_Transmit+0x44>
3418800e:	463e      	mov	r6, r7
34188010:	461f      	mov	r7, r3
34188012:	e7a3      	b.n	34187f5c <HAL_UART_Transmit+0x44>
34188014:	69da      	ldr	r2, [r3, #28]
34188016:	0652      	lsls	r2, r2, #25
34188018:	d4e1      	bmi.n	34187fde <HAL_UART_Transmit+0xc6>
3418801a:	69da      	ldr	r2, [r3, #28]
3418801c:	0652      	lsls	r2, r2, #25
3418801e:	d4de      	bmi.n	34187fde <HAL_UART_Transmit+0xc6>
34188020:	e7f8      	b.n	34188014 <HAL_UART_Transmit+0xfc>
34188022:	69da      	ldr	r2, [r3, #28]
34188024:	0611      	lsls	r1, r2, #24
34188026:	d4b1      	bmi.n	34187f8c <HAL_UART_Transmit+0x74>
34188028:	f7f9 ff9a 	bl	34181f60 <HAL_GetTick>
3418802c:	2320      	movs	r3, #32
3418802e:	2003      	movs	r0, #3
34188030:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34188034:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34188038:	69db      	ldr	r3, [r3, #28]
3418803a:	065b      	lsls	r3, r3, #25
3418803c:	d5f4      	bpl.n	34188028 <HAL_UART_Transmit+0x110>
3418803e:	e7ce      	b.n	34187fde <HAL_UART_Transmit+0xc6>

34188040 <UART_AdvFeatureConfig>:
34188040:	6a83      	ldr	r3, [r0, #40]	@ 0x28
34188042:	b410      	push	{r4}
34188044:	071a      	lsls	r2, r3, #28
34188046:	d506      	bpl.n	34188056 <UART_AdvFeatureConfig+0x16>
34188048:	6801      	ldr	r1, [r0, #0]
3418804a:	6b84      	ldr	r4, [r0, #56]	@ 0x38
3418804c:	684a      	ldr	r2, [r1, #4]
3418804e:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
34188052:	4322      	orrs	r2, r4
34188054:	604a      	str	r2, [r1, #4]
34188056:	07dc      	lsls	r4, r3, #31
34188058:	d506      	bpl.n	34188068 <UART_AdvFeatureConfig+0x28>
3418805a:	6801      	ldr	r1, [r0, #0]
3418805c:	6ac4      	ldr	r4, [r0, #44]	@ 0x2c
3418805e:	684a      	ldr	r2, [r1, #4]
34188060:	f422 3200 	bic.w	r2, r2, #131072	@ 0x20000
34188064:	4322      	orrs	r2, r4
34188066:	604a      	str	r2, [r1, #4]
34188068:	0799      	lsls	r1, r3, #30
3418806a:	d506      	bpl.n	3418807a <UART_AdvFeatureConfig+0x3a>
3418806c:	6801      	ldr	r1, [r0, #0]
3418806e:	6b04      	ldr	r4, [r0, #48]	@ 0x30
34188070:	684a      	ldr	r2, [r1, #4]
34188072:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34188076:	4322      	orrs	r2, r4
34188078:	604a      	str	r2, [r1, #4]
3418807a:	075a      	lsls	r2, r3, #29
3418807c:	d506      	bpl.n	3418808c <UART_AdvFeatureConfig+0x4c>
3418807e:	6801      	ldr	r1, [r0, #0]
34188080:	6b44      	ldr	r4, [r0, #52]	@ 0x34
34188082:	684a      	ldr	r2, [r1, #4]
34188084:	f422 2280 	bic.w	r2, r2, #262144	@ 0x40000
34188088:	4322      	orrs	r2, r4
3418808a:	604a      	str	r2, [r1, #4]
3418808c:	06dc      	lsls	r4, r3, #27
3418808e:	d506      	bpl.n	3418809e <UART_AdvFeatureConfig+0x5e>
34188090:	6801      	ldr	r1, [r0, #0]
34188092:	6bc4      	ldr	r4, [r0, #60]	@ 0x3c
34188094:	688a      	ldr	r2, [r1, #8]
34188096:	f422 5280 	bic.w	r2, r2, #4096	@ 0x1000
3418809a:	4322      	orrs	r2, r4
3418809c:	608a      	str	r2, [r1, #8]
3418809e:	0699      	lsls	r1, r3, #26
341880a0:	d506      	bpl.n	341880b0 <UART_AdvFeatureConfig+0x70>
341880a2:	6801      	ldr	r1, [r0, #0]
341880a4:	6c04      	ldr	r4, [r0, #64]	@ 0x40
341880a6:	688a      	ldr	r2, [r1, #8]
341880a8:	f422 5200 	bic.w	r2, r2, #8192	@ 0x2000
341880ac:	4322      	orrs	r2, r4
341880ae:	608a      	str	r2, [r1, #8]
341880b0:	065a      	lsls	r2, r3, #25
341880b2:	d50a      	bpl.n	341880ca <UART_AdvFeatureConfig+0x8a>
341880b4:	6801      	ldr	r1, [r0, #0]
341880b6:	6c44      	ldr	r4, [r0, #68]	@ 0x44
341880b8:	684a      	ldr	r2, [r1, #4]
341880ba:	f5b4 1f80 	cmp.w	r4, #1048576	@ 0x100000
341880be:	f422 1280 	bic.w	r2, r2, #1048576	@ 0x100000
341880c2:	ea42 0204 	orr.w	r2, r2, r4
341880c6:	604a      	str	r2, [r1, #4]
341880c8:	d00b      	beq.n	341880e2 <UART_AdvFeatureConfig+0xa2>
341880ca:	061b      	lsls	r3, r3, #24
341880cc:	d506      	bpl.n	341880dc <UART_AdvFeatureConfig+0x9c>
341880ce:	6802      	ldr	r2, [r0, #0]
341880d0:	6cc1      	ldr	r1, [r0, #76]	@ 0x4c
341880d2:	6853      	ldr	r3, [r2, #4]
341880d4:	f423 2300 	bic.w	r3, r3, #524288	@ 0x80000
341880d8:	430b      	orrs	r3, r1
341880da:	6053      	str	r3, [r2, #4]
341880dc:	f85d 4b04 	ldr.w	r4, [sp], #4
341880e0:	4770      	bx	lr
341880e2:	684a      	ldr	r2, [r1, #4]
341880e4:	6c84      	ldr	r4, [r0, #72]	@ 0x48
341880e6:	f422 02c0 	bic.w	r2, r2, #6291456	@ 0x600000
341880ea:	4322      	orrs	r2, r4
341880ec:	604a      	str	r2, [r1, #4]
341880ee:	e7ec      	b.n	341880ca <UART_AdvFeatureConfig+0x8a>

341880f0 <UART_CheckIdleState>:
341880f0:	b538      	push	{r3, r4, r5, lr}
341880f2:	2300      	movs	r3, #0
341880f4:	4604      	mov	r4, r0
341880f6:	f8c0 3090 	str.w	r3, [r0, #144]	@ 0x90
341880fa:	f7f9 ff31 	bl	34181f60 <HAL_GetTick>
341880fe:	6821      	ldr	r1, [r4, #0]
34188100:	4605      	mov	r5, r0
34188102:	680b      	ldr	r3, [r1, #0]
34188104:	071b      	lsls	r3, r3, #28
34188106:	d40f      	bmi.n	34188128 <UART_CheckIdleState+0x38>
34188108:	680b      	ldr	r3, [r1, #0]
3418810a:	075a      	lsls	r2, r3, #29
3418810c:	d431      	bmi.n	34188172 <UART_CheckIdleState+0x82>
3418810e:	2300      	movs	r3, #0
34188110:	2220      	movs	r2, #32
34188112:	4618      	mov	r0, r3
34188114:	f8c4 2088 	str.w	r2, [r4, #136]	@ 0x88
34188118:	f8c4 208c 	str.w	r2, [r4, #140]	@ 0x8c
3418811c:	66e3      	str	r3, [r4, #108]	@ 0x6c
3418811e:	6723      	str	r3, [r4, #112]	@ 0x70
34188120:	2300      	movs	r3, #0
34188122:	f884 3084 	strb.w	r3, [r4, #132]	@ 0x84
34188126:	bd38      	pop	{r3, r4, r5, pc}
34188128:	69cb      	ldr	r3, [r1, #28]
3418812a:	0298      	lsls	r0, r3, #10
3418812c:	d4ec      	bmi.n	34188108 <UART_CheckIdleState+0x18>
3418812e:	e00b      	b.n	34188148 <UART_CheckIdleState+0x58>
34188130:	681a      	ldr	r2, [r3, #0]
34188132:	0752      	lsls	r2, r2, #29
34188134:	d505      	bpl.n	34188142 <UART_CheckIdleState+0x52>
34188136:	69da      	ldr	r2, [r3, #28]
34188138:	0710      	lsls	r0, r2, #28
3418813a:	d44b      	bmi.n	341881d4 <UART_CheckIdleState+0xe4>
3418813c:	69da      	ldr	r2, [r3, #28]
3418813e:	0512      	lsls	r2, r2, #20
34188140:	d476      	bmi.n	34188230 <UART_CheckIdleState+0x140>
34188142:	69db      	ldr	r3, [r3, #28]
34188144:	0298      	lsls	r0, r3, #10
34188146:	d4df      	bmi.n	34188108 <UART_CheckIdleState+0x18>
34188148:	f7f9 ff0a 	bl	34181f60 <HAL_GetTick>
3418814c:	6823      	ldr	r3, [r4, #0]
3418814e:	1b42      	subs	r2, r0, r5
34188150:	f1b2 7f00 	cmp.w	r2, #33554432	@ 0x2000000
34188154:	4619      	mov	r1, r3
34188156:	d3eb      	bcc.n	34188130 <UART_CheckIdleState+0x40>
34188158:	e853 2f00 	ldrex	r2, [r3]
3418815c:	f022 0280 	bic.w	r2, r2, #128	@ 0x80
34188160:	e843 2100 	strex	r1, r2, [r3]
34188164:	2900      	cmp	r1, #0
34188166:	d1f7      	bne.n	34188158 <UART_CheckIdleState+0x68>
34188168:	2320      	movs	r3, #32
3418816a:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
3418816e:	2003      	movs	r0, #3
34188170:	e7d6      	b.n	34188120 <UART_CheckIdleState+0x30>
34188172:	69cb      	ldr	r3, [r1, #28]
34188174:	025b      	lsls	r3, r3, #9
34188176:	d4ca      	bmi.n	3418810e <UART_CheckIdleState+0x1e>
34188178:	e00d      	b.n	34188196 <UART_CheckIdleState+0xa6>
3418817a:	681a      	ldr	r2, [r3, #0]
3418817c:	0750      	lsls	r0, r2, #29
3418817e:	d507      	bpl.n	34188190 <UART_CheckIdleState+0xa0>
34188180:	69da      	ldr	r2, [r3, #28]
34188182:	0711      	lsls	r1, r2, #28
34188184:	f100 8082 	bmi.w	3418828c <UART_CheckIdleState+0x19c>
34188188:	69da      	ldr	r2, [r3, #28]
3418818a:	0512      	lsls	r2, r2, #20
3418818c:	f100 80ac 	bmi.w	341882e8 <UART_CheckIdleState+0x1f8>
34188190:	69db      	ldr	r3, [r3, #28]
34188192:	025b      	lsls	r3, r3, #9
34188194:	d4bb      	bmi.n	3418810e <UART_CheckIdleState+0x1e>
34188196:	f7f9 fee3 	bl	34181f60 <HAL_GetTick>
3418819a:	1b43      	subs	r3, r0, r5
3418819c:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
341881a0:	6823      	ldr	r3, [r4, #0]
341881a2:	d3ea      	bcc.n	3418817a <UART_CheckIdleState+0x8a>
341881a4:	e853 2f00 	ldrex	r2, [r3]
341881a8:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341881ac:	e843 2100 	strex	r1, r2, [r3]
341881b0:	2900      	cmp	r1, #0
341881b2:	d1f7      	bne.n	341881a4 <UART_CheckIdleState+0xb4>
341881b4:	f103 0208 	add.w	r2, r3, #8
341881b8:	e852 2f00 	ldrex	r2, [r2]
341881bc:	f022 0201 	bic.w	r2, r2, #1
341881c0:	f103 0008 	add.w	r0, r3, #8
341881c4:	e840 2100 	strex	r1, r2, [r0]
341881c8:	2900      	cmp	r1, #0
341881ca:	d1f3      	bne.n	341881b4 <UART_CheckIdleState+0xc4>
341881cc:	2320      	movs	r3, #32
341881ce:	f8c4 308c 	str.w	r3, [r4, #140]	@ 0x8c
341881d2:	e7cc      	b.n	3418816e <UART_CheckIdleState+0x7e>
341881d4:	2208      	movs	r2, #8
341881d6:	621a      	str	r2, [r3, #32]
341881d8:	e853 2f00 	ldrex	r2, [r3]
341881dc:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341881e0:	e843 2100 	strex	r1, r2, [r3]
341881e4:	2900      	cmp	r1, #0
341881e6:	d1f7      	bne.n	341881d8 <UART_CheckIdleState+0xe8>
341881e8:	4856      	ldr	r0, [pc, #344]	@ (34188344 <UART_CheckIdleState+0x254>)
341881ea:	f103 0208 	add.w	r2, r3, #8
341881ee:	e852 2f00 	ldrex	r2, [r2]
341881f2:	4002      	ands	r2, r0
341881f4:	f103 0508 	add.w	r5, r3, #8
341881f8:	e845 2100 	strex	r1, r2, [r5]
341881fc:	2900      	cmp	r1, #0
341881fe:	d1f4      	bne.n	341881ea <UART_CheckIdleState+0xfa>
34188200:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34188202:	2a01      	cmp	r2, #1
34188204:	d00b      	beq.n	3418821e <UART_CheckIdleState+0x12e>
34188206:	2200      	movs	r2, #0
34188208:	2020      	movs	r0, #32
3418820a:	2108      	movs	r1, #8
3418820c:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
34188210:	6762      	str	r2, [r4, #116]	@ 0x74
34188212:	66e2      	str	r2, [r4, #108]	@ 0x6c
34188214:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34188218:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
3418821c:	e79c      	b.n	34188158 <UART_CheckIdleState+0x68>
3418821e:	e853 2f00 	ldrex	r2, [r3]
34188222:	f022 0210 	bic.w	r2, r2, #16
34188226:	e843 2100 	strex	r1, r2, [r3]
3418822a:	2900      	cmp	r1, #0
3418822c:	d1f7      	bne.n	3418821e <UART_CheckIdleState+0x12e>
3418822e:	e7ea      	b.n	34188206 <UART_CheckIdleState+0x116>
34188230:	f44f 6200 	mov.w	r2, #2048	@ 0x800
34188234:	621a      	str	r2, [r3, #32]
34188236:	e853 2f00 	ldrex	r2, [r3]
3418823a:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
3418823e:	e843 2100 	strex	r1, r2, [r3]
34188242:	2900      	cmp	r1, #0
34188244:	d1f7      	bne.n	34188236 <UART_CheckIdleState+0x146>
34188246:	483f      	ldr	r0, [pc, #252]	@ (34188344 <UART_CheckIdleState+0x254>)
34188248:	f103 0208 	add.w	r2, r3, #8
3418824c:	e852 2f00 	ldrex	r2, [r2]
34188250:	4002      	ands	r2, r0
34188252:	f103 0508 	add.w	r5, r3, #8
34188256:	e845 2100 	strex	r1, r2, [r5]
3418825a:	2900      	cmp	r1, #0
3418825c:	d1f4      	bne.n	34188248 <UART_CheckIdleState+0x158>
3418825e:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34188260:	2a01      	cmp	r2, #1
34188262:	d00a      	beq.n	3418827a <UART_CheckIdleState+0x18a>
34188264:	2200      	movs	r2, #0
34188266:	2120      	movs	r1, #32
34188268:	6762      	str	r2, [r4, #116]	@ 0x74
3418826a:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
3418826e:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34188272:	66e2      	str	r2, [r4, #108]	@ 0x6c
34188274:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34188278:	e76e      	b.n	34188158 <UART_CheckIdleState+0x68>
3418827a:	e853 2f00 	ldrex	r2, [r3]
3418827e:	f022 0210 	bic.w	r2, r2, #16
34188282:	e843 2100 	strex	r1, r2, [r3]
34188286:	2900      	cmp	r1, #0
34188288:	d1f7      	bne.n	3418827a <UART_CheckIdleState+0x18a>
3418828a:	e7eb      	b.n	34188264 <UART_CheckIdleState+0x174>
3418828c:	2208      	movs	r2, #8
3418828e:	621a      	str	r2, [r3, #32]
34188290:	e853 2f00 	ldrex	r2, [r3]
34188294:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34188298:	e843 2100 	strex	r1, r2, [r3]
3418829c:	2900      	cmp	r1, #0
3418829e:	d1f7      	bne.n	34188290 <UART_CheckIdleState+0x1a0>
341882a0:	4828      	ldr	r0, [pc, #160]	@ (34188344 <UART_CheckIdleState+0x254>)
341882a2:	f103 0208 	add.w	r2, r3, #8
341882a6:	e852 2f00 	ldrex	r2, [r2]
341882aa:	4002      	ands	r2, r0
341882ac:	f103 0508 	add.w	r5, r3, #8
341882b0:	e845 2100 	strex	r1, r2, [r5]
341882b4:	2900      	cmp	r1, #0
341882b6:	d1f4      	bne.n	341882a2 <UART_CheckIdleState+0x1b2>
341882b8:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
341882ba:	2a01      	cmp	r2, #1
341882bc:	d00b      	beq.n	341882d6 <UART_CheckIdleState+0x1e6>
341882be:	2200      	movs	r2, #0
341882c0:	2020      	movs	r0, #32
341882c2:	2108      	movs	r1, #8
341882c4:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
341882c8:	6762      	str	r2, [r4, #116]	@ 0x74
341882ca:	66e2      	str	r2, [r4, #108]	@ 0x6c
341882cc:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
341882d0:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
341882d4:	e766      	b.n	341881a4 <UART_CheckIdleState+0xb4>
341882d6:	e853 2f00 	ldrex	r2, [r3]
341882da:	f022 0210 	bic.w	r2, r2, #16
341882de:	e843 2100 	strex	r1, r2, [r3]
341882e2:	2900      	cmp	r1, #0
341882e4:	d1f7      	bne.n	341882d6 <UART_CheckIdleState+0x1e6>
341882e6:	e7ea      	b.n	341882be <UART_CheckIdleState+0x1ce>
341882e8:	f44f 6200 	mov.w	r2, #2048	@ 0x800
341882ec:	621a      	str	r2, [r3, #32]
341882ee:	e853 2f00 	ldrex	r2, [r3]
341882f2:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341882f6:	e843 2100 	strex	r1, r2, [r3]
341882fa:	2900      	cmp	r1, #0
341882fc:	d1f7      	bne.n	341882ee <UART_CheckIdleState+0x1fe>
341882fe:	4811      	ldr	r0, [pc, #68]	@ (34188344 <UART_CheckIdleState+0x254>)
34188300:	f103 0208 	add.w	r2, r3, #8
34188304:	e852 2f00 	ldrex	r2, [r2]
34188308:	4002      	ands	r2, r0
3418830a:	f103 0508 	add.w	r5, r3, #8
3418830e:	e845 2100 	strex	r1, r2, [r5]
34188312:	2900      	cmp	r1, #0
34188314:	d1f4      	bne.n	34188300 <UART_CheckIdleState+0x210>
34188316:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34188318:	2a01      	cmp	r2, #1
3418831a:	d00a      	beq.n	34188332 <UART_CheckIdleState+0x242>
3418831c:	2200      	movs	r2, #0
3418831e:	2120      	movs	r1, #32
34188320:	6762      	str	r2, [r4, #116]	@ 0x74
34188322:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
34188326:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
3418832a:	66e2      	str	r2, [r4, #108]	@ 0x6c
3418832c:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34188330:	e738      	b.n	341881a4 <UART_CheckIdleState+0xb4>
34188332:	e853 2f00 	ldrex	r2, [r3]
34188336:	f022 0210 	bic.w	r2, r2, #16
3418833a:	e843 2100 	strex	r1, r2, [r3]
3418833e:	2900      	cmp	r1, #0
34188340:	d1f7      	bne.n	34188332 <UART_CheckIdleState+0x242>
34188342:	e7eb      	b.n	3418831c <UART_CheckIdleState+0x22c>
34188344:	effffffe 	.word	0xeffffffe

34188348 <HAL_UART_Init>:
34188348:	2800      	cmp	r0, #0
3418834a:	f000 80e2 	beq.w	34188512 <HAL_UART_Init+0x1ca>
3418834e:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
34188352:	b570      	push	{r4, r5, r6, lr}
34188354:	4604      	mov	r4, r0
34188356:	2b00      	cmp	r3, #0
34188358:	d061      	beq.n	3418841e <HAL_UART_Init+0xd6>
3418835a:	2324      	movs	r3, #36	@ 0x24
3418835c:	6825      	ldr	r5, [r4, #0]
3418835e:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34188362:	682b      	ldr	r3, [r5, #0]
34188364:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
34188366:	f023 0301 	bic.w	r3, r3, #1
3418836a:	602b      	str	r3, [r5, #0]
3418836c:	2a00      	cmp	r2, #0
3418836e:	d152      	bne.n	34188416 <HAL_UART_Init+0xce>
34188370:	6926      	ldr	r6, [r4, #16]
34188372:	68a3      	ldr	r3, [r4, #8]
34188374:	6961      	ldr	r1, [r4, #20]
34188376:	4333      	orrs	r3, r6
34188378:	6828      	ldr	r0, [r5, #0]
3418837a:	69e2      	ldr	r2, [r4, #28]
3418837c:	430b      	orrs	r3, r1
3418837e:	499a      	ldr	r1, [pc, #616]	@ (341885e8 <HAL_UART_Init+0x2a0>)
34188380:	4313      	orrs	r3, r2
34188382:	4001      	ands	r1, r0
34188384:	430b      	orrs	r3, r1
34188386:	602b      	str	r3, [r5, #0]
34188388:	686b      	ldr	r3, [r5, #4]
3418838a:	68e0      	ldr	r0, [r4, #12]
3418838c:	4997      	ldr	r1, [pc, #604]	@ (341885ec <HAL_UART_Init+0x2a4>)
3418838e:	f423 5340 	bic.w	r3, r3, #12288	@ 0x3000
34188392:	4303      	orrs	r3, r0
34188394:	428d      	cmp	r5, r1
34188396:	606b      	str	r3, [r5, #4]
34188398:	6a66      	ldr	r6, [r4, #36]	@ 0x24
3418839a:	69a3      	ldr	r3, [r4, #24]
3418839c:	f000 8113 	beq.w	341885c6 <HAL_UART_Init+0x27e>
341883a0:	f101 4170 	add.w	r1, r1, #4026531840	@ 0xf0000000
341883a4:	428d      	cmp	r5, r1
341883a6:	f000 80b9 	beq.w	3418851c <HAL_UART_Init+0x1d4>
341883aa:	68a9      	ldr	r1, [r5, #8]
341883ac:	6a20      	ldr	r0, [r4, #32]
341883ae:	f021 416e 	bic.w	r1, r1, #3992977408	@ 0xee000000
341883b2:	f421 6130 	bic.w	r1, r1, #2816	@ 0xb00
341883b6:	4303      	orrs	r3, r0
341883b8:	430b      	orrs	r3, r1
341883ba:	60ab      	str	r3, [r5, #8]
341883bc:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
341883be:	498c      	ldr	r1, [pc, #560]	@ (341885f0 <HAL_UART_Init+0x2a8>)
341883c0:	f023 030f 	bic.w	r3, r3, #15
341883c4:	4333      	orrs	r3, r6
341883c6:	428d      	cmp	r5, r1
341883c8:	62eb      	str	r3, [r5, #44]	@ 0x2c
341883ca:	d02d      	beq.n	34188428 <HAL_UART_Init+0xe0>
341883cc:	4b89      	ldr	r3, [pc, #548]	@ (341885f4 <HAL_UART_Init+0x2ac>)
341883ce:	429d      	cmp	r5, r3
341883d0:	d065      	beq.n	3418849e <HAL_UART_Init+0x156>
341883d2:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341883d6:	429d      	cmp	r5, r3
341883d8:	f000 8098 	beq.w	3418850c <HAL_UART_Init+0x1c4>
341883dc:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341883e0:	429d      	cmp	r5, r3
341883e2:	f000 8088 	beq.w	341884f6 <HAL_UART_Init+0x1ae>
341883e6:	f1b5 2f50 	cmp.w	r5, #1342197760	@ 0x50005000
341883ea:	f000 8094 	beq.w	34188516 <HAL_UART_Init+0x1ce>
341883ee:	4b82      	ldr	r3, [pc, #520]	@ (341885f8 <HAL_UART_Init+0x2b0>)
341883f0:	429d      	cmp	r5, r3
341883f2:	f000 80da 	beq.w	341885aa <HAL_UART_Init+0x262>
341883f6:	4b81      	ldr	r3, [pc, #516]	@ (341885fc <HAL_UART_Init+0x2b4>)
341883f8:	429d      	cmp	r5, r3
341883fa:	f000 80cc 	beq.w	34188596 <HAL_UART_Init+0x24e>
341883fe:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34188402:	429d      	cmp	r5, r3
34188404:	f000 80d4 	beq.w	341885b0 <HAL_UART_Init+0x268>
34188408:	4b7d      	ldr	r3, [pc, #500]	@ (34188600 <HAL_UART_Init+0x2b8>)
3418840a:	429d      	cmp	r5, r3
3418840c:	f040 80d3 	bne.w	341885b6 <HAL_UART_Init+0x26e>
34188410:	f44f 3180 	mov.w	r1, #65536	@ 0x10000
34188414:	e00a      	b.n	3418842c <HAL_UART_Init+0xe4>
34188416:	4620      	mov	r0, r4
34188418:	f7ff fe12 	bl	34188040 <UART_AdvFeatureConfig>
3418841c:	e7a8      	b.n	34188370 <HAL_UART_Init+0x28>
3418841e:	f880 3084 	strb.w	r3, [r0, #132]	@ 0x84
34188422:	f000 f9dd 	bl	341887e0 <HAL_UART_MspInit>
34188426:	e798      	b.n	3418835a <HAL_UART_Init+0x12>
34188428:	f44f 7180 	mov.w	r1, #256	@ 0x100
3418842c:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34188430:	f04f 0000 	mov.w	r0, #0
34188434:	d03a      	beq.n	341884ac <HAL_UART_Init+0x164>
34188436:	f7fe fcf3 	bl	34186e20 <HAL_RCCEx_GetPeriphCLKFreq>
3418843a:	b1c8      	cbz	r0, 34188470 <HAL_UART_Init+0x128>
3418843c:	4a71      	ldr	r2, [pc, #452]	@ (34188604 <HAL_UART_Init+0x2bc>)
3418843e:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34188440:	6863      	ldr	r3, [r4, #4]
34188442:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
34188446:	f64f 72ef 	movw	r2, #65519	@ 0xffef
3418844a:	fbb0 f0f1 	udiv	r0, r0, r1
3418844e:	eb00 0053 	add.w	r0, r0, r3, lsr #1
34188452:	fbb0 f0f3 	udiv	r0, r0, r3
34188456:	f1a0 0310 	sub.w	r3, r0, #16
3418845a:	4293      	cmp	r3, r2
3418845c:	d84e      	bhi.n	341884fc <HAL_UART_Init+0x1b4>
3418845e:	2200      	movs	r2, #0
34188460:	f04f 1101 	mov.w	r1, #65537	@ 0x10001
34188464:	6823      	ldr	r3, [r4, #0]
34188466:	60d8      	str	r0, [r3, #12]
34188468:	6762      	str	r2, [r4, #116]	@ 0x74
3418846a:	66a1      	str	r1, [r4, #104]	@ 0x68
3418846c:	67a2      	str	r2, [r4, #120]	@ 0x78
3418846e:	e005      	b.n	3418847c <HAL_UART_Init+0x134>
34188470:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34188474:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
34188478:	6823      	ldr	r3, [r4, #0]
3418847a:	66a2      	str	r2, [r4, #104]	@ 0x68
3418847c:	685a      	ldr	r2, [r3, #4]
3418847e:	4620      	mov	r0, r4
34188480:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
34188484:	f422 4290 	bic.w	r2, r2, #18432	@ 0x4800
34188488:	605a      	str	r2, [r3, #4]
3418848a:	689a      	ldr	r2, [r3, #8]
3418848c:	f022 022a 	bic.w	r2, r2, #42	@ 0x2a
34188490:	609a      	str	r2, [r3, #8]
34188492:	681a      	ldr	r2, [r3, #0]
34188494:	f042 0201 	orr.w	r2, r2, #1
34188498:	601a      	str	r2, [r3, #0]
3418849a:	f7ff be29 	b.w	341880f0 <UART_CheckIdleState>
3418849e:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
341884a2:	f44f 7100 	mov.w	r1, #512	@ 0x200
341884a6:	f04f 0000 	mov.w	r0, #0
341884aa:	d1c4      	bne.n	34188436 <HAL_UART_Init+0xee>
341884ac:	f7fe fcb8 	bl	34186e20 <HAL_RCCEx_GetPeriphCLKFreq>
341884b0:	2800      	cmp	r0, #0
341884b2:	d0dd      	beq.n	34188470 <HAL_UART_Init+0x128>
341884b4:	4a53      	ldr	r2, [pc, #332]	@ (34188604 <HAL_UART_Init+0x2bc>)
341884b6:	6a61      	ldr	r1, [r4, #36]	@ 0x24
341884b8:	6863      	ldr	r3, [r4, #4]
341884ba:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
341884be:	085a      	lsrs	r2, r3, #1
341884c0:	fbb0 f0f1 	udiv	r0, r0, r1
341884c4:	eb02 0240 	add.w	r2, r2, r0, lsl #1
341884c8:	fbb2 f2f3 	udiv	r2, r2, r3
341884cc:	f64f 71ef 	movw	r1, #65519	@ 0xffef
341884d0:	f1a2 0310 	sub.w	r3, r2, #16
341884d4:	428b      	cmp	r3, r1
341884d6:	d811      	bhi.n	341884fc <HAL_UART_Init+0x1b4>
341884d8:	2000      	movs	r0, #0
341884da:	f04f 1501 	mov.w	r5, #65537	@ 0x10001
341884de:	f022 010f 	bic.w	r1, r2, #15
341884e2:	6823      	ldr	r3, [r4, #0]
341884e4:	b289      	uxth	r1, r1
341884e6:	f3c2 0242 	ubfx	r2, r2, #1, #3
341884ea:	430a      	orrs	r2, r1
341884ec:	60da      	str	r2, [r3, #12]
341884ee:	6760      	str	r0, [r4, #116]	@ 0x74
341884f0:	66a5      	str	r5, [r4, #104]	@ 0x68
341884f2:	67a0      	str	r0, [r4, #120]	@ 0x78
341884f4:	e7c2      	b.n	3418847c <HAL_UART_Init+0x134>
341884f6:	f44f 6100 	mov.w	r1, #2048	@ 0x800
341884fa:	e797      	b.n	3418842c <HAL_UART_Init+0xe4>
341884fc:	2300      	movs	r3, #0
341884fe:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34188502:	2001      	movs	r0, #1
34188504:	6763      	str	r3, [r4, #116]	@ 0x74
34188506:	66a2      	str	r2, [r4, #104]	@ 0x68
34188508:	67a3      	str	r3, [r4, #120]	@ 0x78
3418850a:	bd70      	pop	{r4, r5, r6, pc}
3418850c:	f44f 6180 	mov.w	r1, #1024	@ 0x400
34188510:	e78c      	b.n	3418842c <HAL_UART_Init+0xe4>
34188512:	2001      	movs	r0, #1
34188514:	4770      	bx	lr
34188516:	f44f 5180 	mov.w	r1, #4096	@ 0x1000
3418851a:	e787      	b.n	3418842c <HAL_UART_Init+0xe4>
3418851c:	2000      	movs	r0, #0
3418851e:	2100      	movs	r1, #0
34188520:	68aa      	ldr	r2, [r5, #8]
34188522:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34188526:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
3418852a:	431a      	orrs	r2, r3
3418852c:	60aa      	str	r2, [r5, #8]
3418852e:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34188530:	f023 030f 	bic.w	r3, r3, #15
34188534:	4333      	orrs	r3, r6
34188536:	62eb      	str	r3, [r5, #44]	@ 0x2c
34188538:	f7fe fc72 	bl	34186e20 <HAL_RCCEx_GetPeriphCLKFreq>
3418853c:	b370      	cbz	r0, 3418859c <HAL_UART_Init+0x254>
3418853e:	4b31      	ldr	r3, [pc, #196]	@ (34188604 <HAL_UART_Init+0x2bc>)
34188540:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34188542:	6865      	ldr	r5, [r4, #4]
34188544:	f833 2012 	ldrh.w	r2, [r3, r2, lsl #1]
34188548:	eb05 0345 	add.w	r3, r5, r5, lsl #1
3418854c:	fbb0 f1f2 	udiv	r1, r0, r2
34188550:	4299      	cmp	r1, r3
34188552:	d3d3      	bcc.n	341884fc <HAL_UART_Init+0x1b4>
34188554:	ebb1 3f05 	cmp.w	r1, r5, lsl #12
34188558:	d8d0      	bhi.n	341884fc <HAL_UART_Init+0x1b4>
3418855a:	2300      	movs	r3, #0
3418855c:	4619      	mov	r1, r3
3418855e:	f7f8 f917 	bl	34180790 <__aeabi_uldivmod>
34188562:	0869      	lsrs	r1, r5, #1
34188564:	4603      	mov	r3, r0
34188566:	f44f 7680 	mov.w	r6, #256	@ 0x100
3418856a:	4608      	mov	r0, r1
3418856c:	2100      	movs	r1, #0
3418856e:	462a      	mov	r2, r5
34188570:	fbe3 0106 	umlal	r0, r1, r3, r6
34188574:	2300      	movs	r3, #0
34188576:	f7f8 f90b 	bl	34180790 <__aeabi_uldivmod>
3418857a:	4b23      	ldr	r3, [pc, #140]	@ (34188608 <HAL_UART_Init+0x2c0>)
3418857c:	f5a0 7240 	sub.w	r2, r0, #768	@ 0x300
34188580:	429a      	cmp	r2, r3
34188582:	d8bb      	bhi.n	341884fc <HAL_UART_Init+0x1b4>
34188584:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34188588:	2100      	movs	r1, #0
3418858a:	6823      	ldr	r3, [r4, #0]
3418858c:	60d8      	str	r0, [r3, #12]
3418858e:	e9c4 111d 	strd	r1, r1, [r4, #116]	@ 0x74
34188592:	66a2      	str	r2, [r4, #104]	@ 0x68
34188594:	e772      	b.n	3418847c <HAL_UART_Init+0x134>
34188596:	f44f 4180 	mov.w	r1, #16384	@ 0x4000
3418859a:	e747      	b.n	3418842c <HAL_UART_Init+0xe4>
3418859c:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
341885a0:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
341885a4:	6823      	ldr	r3, [r4, #0]
341885a6:	66a2      	str	r2, [r4, #104]	@ 0x68
341885a8:	e768      	b.n	3418847c <HAL_UART_Init+0x134>
341885aa:	f44f 5100 	mov.w	r1, #8192	@ 0x2000
341885ae:	e73d      	b.n	3418842c <HAL_UART_Init+0xe4>
341885b0:	f44f 4100 	mov.w	r1, #32768	@ 0x8000
341885b4:	e73a      	b.n	3418842c <HAL_UART_Init+0xe4>
341885b6:	f501 6140 	add.w	r1, r1, #3072	@ 0xc00
341885ba:	1a69      	subs	r1, r5, r1
341885bc:	fab1 f181 	clz	r1, r1
341885c0:	0949      	lsrs	r1, r1, #5
341885c2:	0449      	lsls	r1, r1, #17
341885c4:	e732      	b.n	3418842c <HAL_UART_Init+0xe4>
341885c6:	68aa      	ldr	r2, [r5, #8]
341885c8:	f44f 0000 	mov.w	r0, #8388608	@ 0x800000
341885cc:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
341885d0:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
341885d4:	431a      	orrs	r2, r3
341885d6:	60aa      	str	r2, [r5, #8]
341885d8:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
341885da:	2100      	movs	r1, #0
341885dc:	f023 030f 	bic.w	r3, r3, #15
341885e0:	4333      	orrs	r3, r6
341885e2:	62eb      	str	r3, [r5, #44]	@ 0x2c
341885e4:	e7a8      	b.n	34188538 <HAL_UART_Init+0x1f0>
341885e6:	bf00      	nop
341885e8:	cfff69f3 	.word	0xcfff69f3
341885ec:	56000c00 	.word	0x56000c00
341885f0:	52001000 	.word	0x52001000
341885f4:	50004400 	.word	0x50004400
341885f8:	52001400 	.word	0x52001400
341885fc:	50007800 	.word	0x50007800
34188600:	52001800 	.word	0x52001800
34188604:	3418bc78 	.word	0x3418bc78
34188608:	000ffcff 	.word	0x000ffcff

3418860c <HAL_UARTEx_DisableFifoMode>:
3418860c:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34188610:	2a01      	cmp	r2, #1
34188612:	d017      	beq.n	34188644 <HAL_UARTEx_DisableFifoMode+0x38>
34188614:	4603      	mov	r3, r0
34188616:	2024      	movs	r0, #36	@ 0x24
34188618:	2100      	movs	r1, #0
3418861a:	b430      	push	{r4, r5}
3418861c:	2520      	movs	r5, #32
3418861e:	681a      	ldr	r2, [r3, #0]
34188620:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34188624:	6814      	ldr	r4, [r2, #0]
34188626:	6810      	ldr	r0, [r2, #0]
34188628:	f024 5400 	bic.w	r4, r4, #536870912	@ 0x20000000
3418862c:	f020 0001 	bic.w	r0, r0, #1
34188630:	6010      	str	r0, [r2, #0]
34188632:	6659      	str	r1, [r3, #100]	@ 0x64
34188634:	6014      	str	r4, [r2, #0]
34188636:	f883 1084 	strb.w	r1, [r3, #132]	@ 0x84
3418863a:	4608      	mov	r0, r1
3418863c:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34188640:	bc30      	pop	{r4, r5}
34188642:	4770      	bx	lr
34188644:	2002      	movs	r0, #2
34188646:	4770      	bx	lr

34188648 <HAL_UARTEx_SetTxFifoThreshold>:
34188648:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
3418864c:	2a01      	cmp	r2, #1
3418864e:	d038      	beq.n	341886c2 <HAL_UARTEx_SetTxFifoThreshold+0x7a>
34188650:	4603      	mov	r3, r0
34188652:	2024      	movs	r0, #36	@ 0x24
34188654:	681a      	ldr	r2, [r3, #0]
34188656:	b570      	push	{r4, r5, r6, lr}
34188658:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
3418865c:	6814      	ldr	r4, [r2, #0]
3418865e:	6810      	ldr	r0, [r2, #0]
34188660:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
34188662:	f020 0001 	bic.w	r0, r0, #1
34188666:	6010      	str	r0, [r2, #0]
34188668:	6890      	ldr	r0, [r2, #8]
3418866a:	f020 4060 	bic.w	r0, r0, #3758096384	@ 0xe0000000
3418866e:	4301      	orrs	r1, r0
34188670:	6091      	str	r1, [r2, #8]
34188672:	b31d      	cbz	r5, 341886bc <HAL_UARTEx_SetTxFifoThreshold+0x74>
34188674:	6891      	ldr	r1, [r2, #8]
34188676:	6890      	ldr	r0, [r2, #8]
34188678:	4e13      	ldr	r6, [pc, #76]	@ (341886c8 <HAL_UARTEx_SetTxFifoThreshold+0x80>)
3418867a:	4d14      	ldr	r5, [pc, #80]	@ (341886cc <HAL_UARTEx_SetTxFifoThreshold+0x84>)
3418867c:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34188680:	f3c1 6c42 	ubfx	ip, r1, #25, #3
34188684:	f816 000e 	ldrb.w	r0, [r6, lr]
34188688:	f816 100c 	ldrb.w	r1, [r6, ip]
3418868c:	f815 600e 	ldrb.w	r6, [r5, lr]
34188690:	f815 500c 	ldrb.w	r5, [r5, ip]
34188694:	0100      	lsls	r0, r0, #4
34188696:	0109      	lsls	r1, r1, #4
34188698:	fbb0 f0f6 	udiv	r0, r0, r6
3418869c:	fbb1 f1f5 	udiv	r1, r1, r5
341886a0:	f04f 0c00 	mov.w	ip, #0
341886a4:	2520      	movs	r5, #32
341886a6:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
341886aa:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
341886ae:	6014      	str	r4, [r2, #0]
341886b0:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
341886b4:	4660      	mov	r0, ip
341886b6:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
341886ba:	bd70      	pop	{r4, r5, r6, pc}
341886bc:	2101      	movs	r1, #1
341886be:	4608      	mov	r0, r1
341886c0:	e7ee      	b.n	341886a0 <HAL_UARTEx_SetTxFifoThreshold+0x58>
341886c2:	2002      	movs	r0, #2
341886c4:	4770      	bx	lr
341886c6:	bf00      	nop
341886c8:	3418bc98 	.word	0x3418bc98
341886cc:	3418bc90 	.word	0x3418bc90

341886d0 <HAL_UARTEx_SetRxFifoThreshold>:
341886d0:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
341886d4:	2a01      	cmp	r2, #1
341886d6:	d038      	beq.n	3418874a <HAL_UARTEx_SetRxFifoThreshold+0x7a>
341886d8:	4603      	mov	r3, r0
341886da:	2024      	movs	r0, #36	@ 0x24
341886dc:	681a      	ldr	r2, [r3, #0]
341886de:	b570      	push	{r4, r5, r6, lr}
341886e0:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
341886e4:	6814      	ldr	r4, [r2, #0]
341886e6:	6810      	ldr	r0, [r2, #0]
341886e8:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
341886ea:	f020 0001 	bic.w	r0, r0, #1
341886ee:	6010      	str	r0, [r2, #0]
341886f0:	6890      	ldr	r0, [r2, #8]
341886f2:	f020 6060 	bic.w	r0, r0, #234881024	@ 0xe000000
341886f6:	4301      	orrs	r1, r0
341886f8:	6091      	str	r1, [r2, #8]
341886fa:	b31d      	cbz	r5, 34188744 <HAL_UARTEx_SetRxFifoThreshold+0x74>
341886fc:	6891      	ldr	r1, [r2, #8]
341886fe:	6890      	ldr	r0, [r2, #8]
34188700:	4e13      	ldr	r6, [pc, #76]	@ (34188750 <HAL_UARTEx_SetRxFifoThreshold+0x80>)
34188702:	4d14      	ldr	r5, [pc, #80]	@ (34188754 <HAL_UARTEx_SetRxFifoThreshold+0x84>)
34188704:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34188708:	f3c1 6c42 	ubfx	ip, r1, #25, #3
3418870c:	f816 000e 	ldrb.w	r0, [r6, lr]
34188710:	f816 100c 	ldrb.w	r1, [r6, ip]
34188714:	f815 600e 	ldrb.w	r6, [r5, lr]
34188718:	f815 500c 	ldrb.w	r5, [r5, ip]
3418871c:	0100      	lsls	r0, r0, #4
3418871e:	0109      	lsls	r1, r1, #4
34188720:	fbb0 f0f6 	udiv	r0, r0, r6
34188724:	fbb1 f1f5 	udiv	r1, r1, r5
34188728:	f04f 0c00 	mov.w	ip, #0
3418872c:	2520      	movs	r5, #32
3418872e:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
34188732:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
34188736:	6014      	str	r4, [r2, #0]
34188738:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
3418873c:	4660      	mov	r0, ip
3418873e:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34188742:	bd70      	pop	{r4, r5, r6, pc}
34188744:	2101      	movs	r1, #1
34188746:	4608      	mov	r0, r1
34188748:	e7ee      	b.n	34188728 <HAL_UARTEx_SetRxFifoThreshold+0x58>
3418874a:	2002      	movs	r0, #2
3418874c:	4770      	bx	lr
3418874e:	bf00      	nop
34188750:	3418bc98 	.word	0x3418bc98
34188754:	3418bc90 	.word	0x3418bc90

34188758 <BSP_LED_Init>:
34188758:	2140      	movs	r1, #64	@ 0x40
3418875a:	b5f0      	push	{r4, r5, r6, r7, lr}
3418875c:	4a14      	ldr	r2, [pc, #80]	@ (341887b0 <BSP_LED_Init+0x58>)
3418875e:	b089      	sub	sp, #36	@ 0x24
34188760:	f8c2 1a5c 	str.w	r1, [r2, #2652]	@ 0xa5c
34188764:	4603      	mov	r3, r0
34188766:	f8d2 225c 	ldr.w	r2, [r2, #604]	@ 0x25c
3418876a:	b9d0      	cbnz	r0, 341887a2 <BSP_LED_Init+0x4a>
3418876c:	9200      	str	r2, [sp, #0]
3418876e:	9a00      	ldr	r2, [sp, #0]
34188770:	2701      	movs	r7, #1
34188772:	2400      	movs	r4, #0
34188774:	2203      	movs	r2, #3
34188776:	480f      	ldr	r0, [pc, #60]	@ (341887b4 <BSP_LED_Init+0x5c>)
34188778:	490f      	ldr	r1, [pc, #60]	@ (341887b8 <BSP_LED_Init+0x60>)
3418877a:	f850 5023 	ldr.w	r5, [r0, r3, lsl #2]
3418877e:	f831 6013 	ldrh.w	r6, [r1, r3, lsl #1]
34188782:	4628      	mov	r0, r5
34188784:	a903      	add	r1, sp, #12
34188786:	e9cd 4205 	strd	r4, r2, [sp, #20]
3418878a:	e9cd 6703 	strd	r6, r7, [sp, #12]
3418878e:	f7f9 fc53 	bl	34182038 <HAL_GPIO_Init>
34188792:	4628      	mov	r0, r5
34188794:	463a      	mov	r2, r7
34188796:	4631      	mov	r1, r6
34188798:	f7f9 fe48 	bl	3418242c <HAL_GPIO_WritePin>
3418879c:	4620      	mov	r0, r4
3418879e:	b009      	add	sp, #36	@ 0x24
341887a0:	bdf0      	pop	{r4, r5, r6, r7, pc}
341887a2:	2801      	cmp	r0, #1
341887a4:	bf0b      	itete	eq
341887a6:	9201      	streq	r2, [sp, #4]
341887a8:	9202      	strne	r2, [sp, #8]
341887aa:	9a01      	ldreq	r2, [sp, #4]
341887ac:	9a02      	ldrne	r2, [sp, #8]
341887ae:	e7df      	b.n	34188770 <BSP_LED_Init+0x18>
341887b0:	56028000 	.word	0x56028000
341887b4:	3418bca0 	.word	0x3418bca0
341887b8:	3418bcac 	.word	0x3418bcac

341887bc <BSP_LED_On>:
341887bc:	b508      	push	{r3, lr}
341887be:	4905      	ldr	r1, [pc, #20]	@ (341887d4 <BSP_LED_On+0x18>)
341887c0:	4b05      	ldr	r3, [pc, #20]	@ (341887d8 <BSP_LED_On+0x1c>)
341887c2:	f831 1010 	ldrh.w	r1, [r1, r0, lsl #1]
341887c6:	2200      	movs	r2, #0
341887c8:	f853 0020 	ldr.w	r0, [r3, r0, lsl #2]
341887cc:	f7f9 fe2e 	bl	3418242c <HAL_GPIO_WritePin>
341887d0:	2000      	movs	r0, #0
341887d2:	bd08      	pop	{r3, pc}
341887d4:	3418bcac 	.word	0x3418bcac
341887d8:	3418bca0 	.word	0x3418bca0

341887dc <HAL_MspInit>:
341887dc:	4770      	bx	lr
341887de:	bf00      	nop

341887e0 <HAL_UART_MspInit>:
341887e0:	b570      	push	{r4, r5, r6, lr}
341887e2:	2100      	movs	r1, #0
341887e4:	4604      	mov	r4, r0
341887e6:	b0ec      	sub	sp, #432	@ 0x1b0
341887e8:	f44f 72c8 	mov.w	r2, #400	@ 0x190
341887ec:	a808      	add	r0, sp, #32
341887ee:	e9cd 1102 	strd	r1, r1, [sp, #8]
341887f2:	e9cd 1104 	strd	r1, r1, [sp, #16]
341887f6:	9106      	str	r1, [sp, #24]
341887f8:	f001 fb3a 	bl	34189e70 <memset>
341887fc:	4b1c      	ldr	r3, [pc, #112]	@ (34188870 <HAL_UART_MspInit+0x90>)
341887fe:	6822      	ldr	r2, [r4, #0]
34188800:	429a      	cmp	r2, r3
34188802:	d001      	beq.n	34188808 <HAL_UART_MspInit+0x28>
34188804:	b06c      	add	sp, #432	@ 0x1b0
34188806:	bd70      	pop	{r4, r5, r6, pc}
34188808:	2200      	movs	r2, #0
3418880a:	f44f 7380 	mov.w	r3, #256	@ 0x100
3418880e:	4919      	ldr	r1, [pc, #100]	@ (34188874 <HAL_UART_MspInit+0x94>)
34188810:	a808      	add	r0, sp, #32
34188812:	e9cd 2308 	strd	r2, r3, [sp, #32]
34188816:	915c      	str	r1, [sp, #368]	@ 0x170
34188818:	f7fa fea4 	bl	34183564 <HAL_RCCEx_PeriphCLKConfig>
3418881c:	b9d8      	cbnz	r0, 34188856 <HAL_UART_MspInit+0x76>
3418881e:	2410      	movs	r4, #16
34188820:	ed9f 6b0f 	vldr	d6, [pc, #60]	@ 34188860 <HAL_UART_MspInit+0x80>
34188824:	ed9f 7b10 	vldr	d7, [pc, #64]	@ 34188868 <HAL_UART_MspInit+0x88>
34188828:	2507      	movs	r5, #7
3418882a:	4b13      	ldr	r3, [pc, #76]	@ (34188878 <HAL_UART_MspInit+0x98>)
3418882c:	a902      	add	r1, sp, #8
3418882e:	f8c3 4a6c 	str.w	r4, [r3, #2668]	@ 0xa6c
34188832:	f8d3 626c 	ldr.w	r6, [r3, #620]	@ 0x26c
34188836:	4811      	ldr	r0, [pc, #68]	@ (3418887c <HAL_UART_MspInit+0x9c>)
34188838:	9601      	str	r6, [sp, #4]
3418883a:	9e01      	ldr	r6, [sp, #4]
3418883c:	f8c3 4a5c 	str.w	r4, [r3, #2652]	@ 0xa5c
34188840:	f8d3 325c 	ldr.w	r3, [r3, #604]	@ 0x25c
34188844:	ed81 7f00 	vstrw.32	q3, [r1, #0]
34188848:	9300      	str	r3, [sp, #0]
3418884a:	9b00      	ldr	r3, [sp, #0]
3418884c:	9506      	str	r5, [sp, #24]
3418884e:	f7f9 fbf3 	bl	34182038 <HAL_GPIO_Init>
34188852:	b06c      	add	sp, #432	@ 0x1b0
34188854:	bd70      	pop	{r4, r5, r6, pc}
34188856:	f7f8 fb1f 	bl	34180e98 <Error_Handler>
3418885a:	e7e0      	b.n	3418881e <HAL_UART_MspInit+0x3e>
3418885c:	f3af 8000 	nop.w
34188860:	00000060 	.word	0x00000060
34188864:	00000002 	.word	0x00000002
34188868:	00000001 	.word	0x00000001
3418886c:	00000003 	.word	0x00000003
34188870:	52001000 	.word	0x52001000
34188874:	07000030 	.word	0x07000030
34188878:	56028000 	.word	0x56028000
3418887c:	56021000 	.word	0x56021000

34188880 <NMI_Handler>:
34188880:	e7fe      	b.n	34188880 <NMI_Handler>
34188882:	bf00      	nop

34188884 <HardFault_Handler>:
34188884:	e7fe      	b.n	34188884 <HardFault_Handler>
34188886:	bf00      	nop

34188888 <MemManage_Handler>:
34188888:	e7fe      	b.n	34188888 <MemManage_Handler>
3418888a:	bf00      	nop

3418888c <BusFault_Handler>:
3418888c:	e7fe      	b.n	3418888c <BusFault_Handler>
3418888e:	bf00      	nop

34188890 <UsageFault_Handler>:
34188890:	e7fe      	b.n	34188890 <UsageFault_Handler>
34188892:	bf00      	nop

34188894 <SecureFault_Handler>:
34188894:	e7fe      	b.n	34188894 <SecureFault_Handler>
34188896:	bf00      	nop

34188898 <SVC_Handler>:
34188898:	4770      	bx	lr
3418889a:	bf00      	nop

3418889c <DebugMon_Handler>:
3418889c:	4770      	bx	lr
3418889e:	bf00      	nop

341888a0 <PendSV_Handler>:
341888a0:	4770      	bx	lr
341888a2:	bf00      	nop

341888a4 <SysTick_Handler>:
341888a4:	f7f9 bb50 	b.w	34181f48 <HAL_IncTick>

341888a8 <_getpid>:
341888a8:	2001      	movs	r0, #1
341888aa:	4770      	bx	lr

341888ac <_kill>:
341888ac:	b508      	push	{r3, lr}
341888ae:	f001 fb31 	bl	34189f14 <__errno>
341888b2:	2216      	movs	r2, #22
341888b4:	4603      	mov	r3, r0
341888b6:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341888ba:	601a      	str	r2, [r3, #0]
341888bc:	bd08      	pop	{r3, pc}
341888be:	bf00      	nop

341888c0 <_exit>:
341888c0:	b508      	push	{r3, lr}
341888c2:	f001 fb27 	bl	34189f14 <__errno>
341888c6:	2316      	movs	r3, #22
341888c8:	6003      	str	r3, [r0, #0]
341888ca:	e7fe      	b.n	341888ca <_exit+0xa>

341888cc <_read>:
341888cc:	b570      	push	{r4, r5, r6, lr}
341888ce:	1e16      	subs	r6, r2, #0
341888d0:	dd07      	ble.n	341888e2 <_read+0x16>
341888d2:	460c      	mov	r4, r1
341888d4:	198d      	adds	r5, r1, r6
341888d6:	f3af 8000 	nop.w
341888da:	f804 0b01 	strb.w	r0, [r4], #1
341888de:	42a5      	cmp	r5, r4
341888e0:	d1f9      	bne.n	341888d6 <_read+0xa>
341888e2:	4630      	mov	r0, r6
341888e4:	bd70      	pop	{r4, r5, r6, pc}
341888e6:	bf00      	nop

341888e8 <_write>:
341888e8:	b570      	push	{r4, r5, r6, lr}
341888ea:	1e16      	subs	r6, r2, #0
341888ec:	dd07      	ble.n	341888fe <_write+0x16>
341888ee:	460c      	mov	r4, r1
341888f0:	198d      	adds	r5, r1, r6
341888f2:	f814 0b01 	ldrb.w	r0, [r4], #1
341888f6:	f7f8 fabf 	bl	34180e78 <__io_putchar>
341888fa:	42a5      	cmp	r5, r4
341888fc:	d1f9      	bne.n	341888f2 <_write+0xa>
341888fe:	4630      	mov	r0, r6
34188900:	bd70      	pop	{r4, r5, r6, pc}
34188902:	bf00      	nop

34188904 <_close>:
34188904:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34188908:	4770      	bx	lr
3418890a:	bf00      	nop

3418890c <_fstat>:
3418890c:	f44f 5300 	mov.w	r3, #8192	@ 0x2000
34188910:	2000      	movs	r0, #0
34188912:	604b      	str	r3, [r1, #4]
34188914:	4770      	bx	lr
34188916:	bf00      	nop

34188918 <_isatty>:
34188918:	2001      	movs	r0, #1
3418891a:	4770      	bx	lr

3418891c <_lseek>:
3418891c:	2000      	movs	r0, #0
3418891e:	4770      	bx	lr

34188920 <_sbrk>:
34188920:	490d      	ldr	r1, [pc, #52]	@ (34188958 <_sbrk+0x38>)
34188922:	4603      	mov	r3, r0
34188924:	b510      	push	{r4, lr}
34188926:	4a0d      	ldr	r2, [pc, #52]	@ (3418895c <_sbrk+0x3c>)
34188928:	4c0d      	ldr	r4, [pc, #52]	@ (34188960 <_sbrk+0x40>)
3418892a:	6808      	ldr	r0, [r1, #0]
3418892c:	1b12      	subs	r2, r2, r4
3418892e:	b120      	cbz	r0, 3418893a <_sbrk+0x1a>
34188930:	4403      	add	r3, r0
34188932:	4293      	cmp	r3, r2
34188934:	d807      	bhi.n	34188946 <_sbrk+0x26>
34188936:	600b      	str	r3, [r1, #0]
34188938:	bd10      	pop	{r4, pc}
3418893a:	4c0a      	ldr	r4, [pc, #40]	@ (34188964 <_sbrk+0x44>)
3418893c:	4620      	mov	r0, r4
3418893e:	4403      	add	r3, r0
34188940:	4293      	cmp	r3, r2
34188942:	600c      	str	r4, [r1, #0]
34188944:	d9f7      	bls.n	34188936 <_sbrk+0x16>
34188946:	f001 fae5 	bl	34189f14 <__errno>
3418894a:	220c      	movs	r2, #12
3418894c:	4603      	mov	r3, r0
3418894e:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34188952:	601a      	str	r2, [r3, #0]
34188954:	bd10      	pop	{r4, pc}
34188956:	bf00      	nop
34188958:	341d41b0 	.word	0x341d41b0
3418895c:	34200000 	.word	0x34200000
34188960:	00002000 	.word	0x00002000
34188964:	341d4300 	.word	0x341d4300

34188968 <SystemInit>:
34188968:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
3418896c:	4b54      	ldr	r3, [pc, #336]	@ (34188ac0 <SystemInit+0x158>)
3418896e:	4c55      	ldr	r4, [pc, #340]	@ (34188ac4 <SystemInit+0x15c>)
34188970:	2200      	movs	r2, #0
34188972:	609c      	str	r4, [r3, #8]
34188974:	2001      	movs	r0, #1
34188976:	f04f 0e04 	mov.w	lr, #4
3418897a:	2705      	movs	r7, #5
3418897c:	2606      	movs	r6, #6
3418897e:	2407      	movs	r4, #7
34188980:	f04f 0902 	mov.w	r9, #2
34188984:	f04f 0803 	mov.w	r8, #3
34188988:	f240 2587 	movw	r5, #647	@ 0x287
3418898c:	494e      	ldr	r1, [pc, #312]	@ (34188ac8 <SystemInit+0x160>)
3418898e:	f501 5c80 	add.w	ip, r1, #4096	@ 0x1000
34188992:	f8c1 0a18 	str.w	r0, [r1, #2584]	@ 0xa18
34188996:	f8cc 0218 	str.w	r0, [ip, #536]	@ 0x218
3418899a:	f8cc 0258 	str.w	r0, [ip, #600]	@ 0x258
3418899e:	f8c3 20d8 	str.w	r2, [r3, #216]	@ 0xd8
341889a2:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341889a6:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341889aa:	f8c3 00d8 	str.w	r0, [r3, #216]	@ 0xd8
341889ae:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341889b2:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341889b6:	f8c3 90d8 	str.w	r9, [r3, #216]	@ 0xd8
341889ba:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341889be:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341889c2:	f8c3 80d8 	str.w	r8, [r3, #216]	@ 0xd8
341889c6:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341889ca:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341889ce:	f8c3 e0d8 	str.w	lr, [r3, #216]	@ 0xd8
341889d2:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341889d6:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341889da:	f8c3 70d8 	str.w	r7, [r3, #216]	@ 0xd8
341889de:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341889e2:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341889e6:	f8c3 60d8 	str.w	r6, [r3, #216]	@ 0xd8
341889ea:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341889ee:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341889f2:	f8c3 40d8 	str.w	r4, [r3, #216]	@ 0xd8
341889f6:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341889fa:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341889fe:	f8c1 0a78 	str.w	r0, [r1, #2680]	@ 0xa78
34188a02:	4c32      	ldr	r4, [pc, #200]	@ (34188acc <SystemInit+0x164>)
34188a04:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188a08:	689a      	ldr	r2, [r3, #8]
34188a0a:	f44f 5640 	mov.w	r6, #12288	@ 0x3000
34188a0e:	6122      	str	r2, [r4, #16]
34188a10:	4a2f      	ldr	r2, [pc, #188]	@ (34188ad0 <SystemInit+0x168>)
34188a12:	2740      	movs	r7, #64	@ 0x40
34188a14:	f8d2 e034 	ldr.w	lr, [r2, #52]	@ 0x34
34188a18:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
34188a1c:	f8c2 e034 	str.w	lr, [r2, #52]	@ 0x34
34188a20:	f8d2 e038 	ldr.w	lr, [r2, #56]	@ 0x38
34188a24:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
34188a28:	f8c2 e038 	str.w	lr, [r2, #56]	@ 0x38
34188a2c:	f8d2 e03c 	ldr.w	lr, [r2, #60]	@ 0x3c
34188a30:	f44e 7e40 	orr.w	lr, lr, #768	@ 0x300
34188a34:	f8c2 e03c 	str.w	lr, [r2, #60]	@ 0x3c
34188a38:	6565      	str	r5, [r4, #84]	@ 0x54
34188a3a:	65e5      	str	r5, [r4, #92]	@ 0x5c
34188a3c:	6465      	str	r5, [r4, #68]	@ 0x44
34188a3e:	64e5      	str	r5, [r4, #76]	@ 0x4c
34188a40:	6665      	str	r5, [r4, #100]	@ 0x64
34188a42:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
34188a44:	f445 5580 	orr.w	r5, r5, #4096	@ 0x1000
34188a48:	63d5      	str	r5, [r2, #60]	@ 0x3c
34188a4a:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
34188a4c:	f045 0510 	orr.w	r5, r5, #16
34188a50:	63d5      	str	r5, [r2, #60]	@ 0x3c
34188a52:	6bd2      	ldr	r2, [r2, #60]	@ 0x3c
34188a54:	f8d1 2274 	ldr.w	r2, [r1, #628]	@ 0x274
34188a58:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34188a5c:	f8c1 2274 	str.w	r2, [r1, #628]	@ 0x274
34188a60:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188a64:	f042 0210 	orr.w	r2, r2, #16
34188a68:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
34188a6c:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188a70:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188a74:	f022 0210 	bic.w	r2, r2, #16
34188a78:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
34188a7c:	f8c1 6a20 	str.w	r6, [r1, #2592]	@ 0xa20
34188a80:	f8cc 6220 	str.w	r6, [ip, #544]	@ 0x220
34188a84:	f8c1 0a24 	str.w	r0, [r1, #2596]	@ 0xa24
34188a88:	f8cc 0224 	str.w	r0, [ip, #548]	@ 0x224
34188a8c:	f8cc 0264 	str.w	r0, [ip, #612]	@ 0x264
34188a90:	f8cc 725c 	str.w	r7, [ip, #604]	@ 0x25c
34188a94:	6922      	ldr	r2, [r4, #16]
34188a96:	f8cc 0278 	str.w	r0, [ip, #632]	@ 0x278
34188a9a:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
34188a9e:	f101 410a 	add.w	r1, r1, #2315255808	@ 0x8a000000
34188aa2:	f442 0270 	orr.w	r2, r2, #15728640	@ 0xf00000
34188aa6:	f501 41da 	add.w	r1, r1, #27904	@ 0x6d00
34188aaa:	f8c3 2088 	str.w	r2, [r3, #136]	@ 0x88
34188aae:	f8d1 3088 	ldr.w	r3, [r1, #136]	@ 0x88
34188ab2:	f443 0370 	orr.w	r3, r3, #15728640	@ 0xf00000
34188ab6:	f8c1 3088 	str.w	r3, [r1, #136]	@ 0x88
34188aba:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
34188abe:	bf00      	nop
34188ac0:	e000ed00 	.word	0xe000ed00
34188ac4:	34180400 	.word	0x34180400
34188ac8:	56028000 	.word	0x56028000
34188acc:	56008000 	.word	0x56008000
34188ad0:	56024800 	.word	0x56024800

34188ad4 <SystemCoreClockUpdate>:
34188ad4:	4a71      	ldr	r2, [pc, #452]	@ (34188c9c <SystemCoreClockUpdate+0x1c8>)
34188ad6:	6a13      	ldr	r3, [r2, #32]
34188ad8:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34188adc:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34188ae0:	d03a      	beq.n	34188b58 <SystemCoreClockUpdate+0x84>
34188ae2:	d808      	bhi.n	34188af6 <SystemCoreClockUpdate+0x22>
34188ae4:	2b00      	cmp	r3, #0
34188ae6:	d03b      	beq.n	34188b60 <SystemCoreClockUpdate+0x8c>
34188ae8:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34188aea:	0598      	lsls	r0, r3, #22
34188aec:	d444      	bmi.n	34188b78 <SystemCoreClockUpdate+0xa4>
34188aee:	4b6c      	ldr	r3, [pc, #432]	@ (34188ca0 <SystemCoreClockUpdate+0x1cc>)
34188af0:	4a6c      	ldr	r2, [pc, #432]	@ (34188ca4 <SystemCoreClockUpdate+0x1d0>)
34188af2:	6013      	str	r3, [r2, #0]
34188af4:	4770      	bx	lr
34188af6:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34188afa:	d139      	bne.n	34188b70 <SystemCoreClockUpdate+0x9c>
34188afc:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34188b00:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34188b04:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34188b08:	d03a      	beq.n	34188b80 <SystemCoreClockUpdate+0xac>
34188b0a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34188b0e:	f000 8089 	beq.w	34188c24 <SystemCoreClockUpdate+0x150>
34188b12:	2b00      	cmp	r3, #0
34188b14:	d17b      	bne.n	34188c0e <SystemCoreClockUpdate+0x13a>
34188b16:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34188b1a:	0119      	lsls	r1, r3, #4
34188b1c:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188b20:	f140 808c 	bpl.w	34188c3c <SystemCoreClockUpdate+0x168>
34188b24:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188b28:	f000 809f 	beq.w	34188c6a <SystemCoreClockUpdate+0x196>
34188b2c:	f200 8092 	bhi.w	34188c54 <SystemCoreClockUpdate+0x180>
34188b30:	2800      	cmp	r0, #0
34188b32:	f000 8088 	beq.w	34188c46 <SystemCoreClockUpdate+0x172>
34188b36:	4b59      	ldr	r3, [pc, #356]	@ (34188c9c <SystemCoreClockUpdate+0x1c8>)
34188b38:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188b3a:	059b      	lsls	r3, r3, #22
34188b3c:	f100 80a3 	bmi.w	34188c86 <SystemCoreClockUpdate+0x1b2>
34188b40:	4b57      	ldr	r3, [pc, #348]	@ (34188ca0 <SystemCoreClockUpdate+0x1cc>)
34188b42:	4a56      	ldr	r2, [pc, #344]	@ (34188c9c <SystemCoreClockUpdate+0x1c8>)
34188b44:	f8d2 20c4 	ldr.w	r2, [r2, #196]	@ 0xc4
34188b48:	f3c2 4207 	ubfx	r2, r2, #16, #8
34188b4c:	3201      	adds	r2, #1
34188b4e:	fbb3 f3f2 	udiv	r3, r3, r2
34188b52:	4a54      	ldr	r2, [pc, #336]	@ (34188ca4 <SystemCoreClockUpdate+0x1d0>)
34188b54:	6013      	str	r3, [r2, #0]
34188b56:	4770      	bx	lr
34188b58:	4b53      	ldr	r3, [pc, #332]	@ (34188ca8 <SystemCoreClockUpdate+0x1d4>)
34188b5a:	4a52      	ldr	r2, [pc, #328]	@ (34188ca4 <SystemCoreClockUpdate+0x1d0>)
34188b5c:	6013      	str	r3, [r2, #0]
34188b5e:	4770      	bx	lr
34188b60:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188b62:	4b52      	ldr	r3, [pc, #328]	@ (34188cac <SystemCoreClockUpdate+0x1d8>)
34188b64:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188b68:	40d3      	lsrs	r3, r2
34188b6a:	4a4e      	ldr	r2, [pc, #312]	@ (34188ca4 <SystemCoreClockUpdate+0x1d0>)
34188b6c:	6013      	str	r3, [r2, #0]
34188b6e:	4770      	bx	lr
34188b70:	2300      	movs	r3, #0
34188b72:	4a4c      	ldr	r2, [pc, #304]	@ (34188ca4 <SystemCoreClockUpdate+0x1d0>)
34188b74:	6013      	str	r3, [r2, #0]
34188b76:	4770      	bx	lr
34188b78:	4b4d      	ldr	r3, [pc, #308]	@ (34188cb0 <SystemCoreClockUpdate+0x1dc>)
34188b7a:	4a4a      	ldr	r2, [pc, #296]	@ (34188ca4 <SystemCoreClockUpdate+0x1d0>)
34188b7c:	6013      	str	r3, [r2, #0]
34188b7e:	4770      	bx	lr
34188b80:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34188b84:	0119      	lsls	r1, r3, #4
34188b86:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188b8a:	d4cb      	bmi.n	34188b24 <SystemCoreClockUpdate+0x50>
34188b8c:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188b90:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188b94:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188b98:	f3c3 230b 	ubfx	r3, r3, #8, #12
34188b9c:	ee07 3a90 	vmov	s15, r3
34188ba0:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
34188ba4:	ee06 3a90 	vmov	s13, r3
34188ba8:	f3c2 63c2 	ubfx	r3, r2, #27, #3
34188bac:	ee06 3a10 	vmov	s12, r3
34188bb0:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188bb4:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188bb8:	ee05 ca90 	vmov	s11, ip
34188bbc:	ee07 3a10 	vmov	s14, r3
34188bc0:	d05e      	beq.n	34188c80 <SystemCoreClockUpdate+0x1ac>
34188bc2:	d84c      	bhi.n	34188c5e <SystemCoreClockUpdate+0x18a>
34188bc4:	2800      	cmp	r0, #0
34188bc6:	d052      	beq.n	34188c6e <SystemCoreClockUpdate+0x19a>
34188bc8:	4b34      	ldr	r3, [pc, #208]	@ (34188c9c <SystemCoreClockUpdate+0x1c8>)
34188bca:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188bcc:	059a      	lsls	r2, r3, #22
34188bce:	d561      	bpl.n	34188c94 <SystemCoreClockUpdate+0x1c0>
34188bd0:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188cb0 <SystemCoreClockUpdate+0x1dc>
34188bd4:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188bd8:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34188bdc:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34188be0:	eddf 4a34 	vldr	s9, [pc, #208]	@ 34188cb4 <SystemCoreClockUpdate+0x1e0>
34188be4:	eee6 7aa4 	vfma.f32	s15, s13, s9
34188be8:	eef8 5ae5 	vcvt.f32.s32	s11, s11
34188bec:	ee67 7a85 	vmul.f32	s15, s15, s10
34188bf0:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34188bf4:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34188bf8:	eec7 6aa5 	vdiv.f32	s13, s15, s11
34188bfc:	ee26 7a07 	vmul.f32	s14, s12, s14
34188c00:	eec6 7a87 	vdiv.f32	s15, s13, s14
34188c04:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34188c08:	ee17 3a90 	vmov	r3, s15
34188c0c:	e799      	b.n	34188b42 <SystemCoreClockUpdate+0x6e>
34188c0e:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34188c12:	0119      	lsls	r1, r3, #4
34188c14:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188c18:	d484      	bmi.n	34188b24 <SystemCoreClockUpdate+0x50>
34188c1a:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
34188c1e:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
34188c22:	e7b7      	b.n	34188b94 <SystemCoreClockUpdate+0xc0>
34188c24:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34188c28:	0119      	lsls	r1, r3, #4
34188c2a:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188c2e:	f53f af79 	bmi.w	34188b24 <SystemCoreClockUpdate+0x50>
34188c32:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
34188c36:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
34188c3a:	e7ab      	b.n	34188b94 <SystemCoreClockUpdate+0xc0>
34188c3c:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188c40:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
34188c44:	e7a6      	b.n	34188b94 <SystemCoreClockUpdate+0xc0>
34188c46:	4a15      	ldr	r2, [pc, #84]	@ (34188c9c <SystemCoreClockUpdate+0x1c8>)
34188c48:	4b18      	ldr	r3, [pc, #96]	@ (34188cac <SystemCoreClockUpdate+0x1d8>)
34188c4a:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188c4c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188c50:	40d3      	lsrs	r3, r2
34188c52:	e776      	b.n	34188b42 <SystemCoreClockUpdate+0x6e>
34188c54:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188c58:	d11a      	bne.n	34188c90 <SystemCoreClockUpdate+0x1bc>
34188c5a:	4b17      	ldr	r3, [pc, #92]	@ (34188cb8 <SystemCoreClockUpdate+0x1e4>)
34188c5c:	e771      	b.n	34188b42 <SystemCoreClockUpdate+0x6e>
34188c5e:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188c62:	d112      	bne.n	34188c8a <SystemCoreClockUpdate+0x1b6>
34188c64:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188cb8 <SystemCoreClockUpdate+0x1e4>
34188c68:	e7b4      	b.n	34188bd4 <SystemCoreClockUpdate+0x100>
34188c6a:	4b0f      	ldr	r3, [pc, #60]	@ (34188ca8 <SystemCoreClockUpdate+0x1d4>)
34188c6c:	e769      	b.n	34188b42 <SystemCoreClockUpdate+0x6e>
34188c6e:	4a0b      	ldr	r2, [pc, #44]	@ (34188c9c <SystemCoreClockUpdate+0x1c8>)
34188c70:	4b0e      	ldr	r3, [pc, #56]	@ (34188cac <SystemCoreClockUpdate+0x1d8>)
34188c72:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188c74:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188c78:	40d3      	lsrs	r3, r2
34188c7a:	ee05 3a10 	vmov	s10, r3
34188c7e:	e7a9      	b.n	34188bd4 <SystemCoreClockUpdate+0x100>
34188c80:	ed9f 5a09 	vldr	s10, [pc, #36]	@ 34188ca8 <SystemCoreClockUpdate+0x1d4>
34188c84:	e7a6      	b.n	34188bd4 <SystemCoreClockUpdate+0x100>
34188c86:	4b0a      	ldr	r3, [pc, #40]	@ (34188cb0 <SystemCoreClockUpdate+0x1dc>)
34188c88:	e75b      	b.n	34188b42 <SystemCoreClockUpdate+0x6e>
34188c8a:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 34188cbc <SystemCoreClockUpdate+0x1e8>
34188c8e:	e7a3      	b.n	34188bd8 <SystemCoreClockUpdate+0x104>
34188c90:	2300      	movs	r3, #0
34188c92:	e756      	b.n	34188b42 <SystemCoreClockUpdate+0x6e>
34188c94:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188ca0 <SystemCoreClockUpdate+0x1cc>
34188c98:	e79c      	b.n	34188bd4 <SystemCoreClockUpdate+0x100>
34188c9a:	bf00      	nop
34188c9c:	56028000 	.word	0x56028000
34188ca0:	003d0900 	.word	0x003d0900
34188ca4:	341c7808 	.word	0x341c7808
34188ca8:	02dc6c00 	.word	0x02dc6c00
34188cac:	03d09000 	.word	0x03d09000
34188cb0:	00f42400 	.word	0x00f42400
34188cb4:	33800000 	.word	0x33800000
34188cb8:	00bb8000 	.word	0x00bb8000
34188cbc:	00000000 	.word	0x00000000

34188cc0 <__acle_se_SECURE_SystemCoreClockUpdate>:
34188cc0:	ed6d cf81 	vstr	FPCXTNS, [sp, #-4]!
34188cc4:	4a6f      	ldr	r2, [pc, #444]	@ (34188e84 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188cc6:	6a13      	ldr	r3, [r2, #32]
34188cc8:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34188ccc:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34188cd0:	d036      	beq.n	34188d40 <__acle_se_SECURE_SystemCoreClockUpdate+0x80>
34188cd2:	d806      	bhi.n	34188ce2 <__acle_se_SECURE_SystemCoreClockUpdate+0x22>
34188cd4:	2b00      	cmp	r3, #0
34188cd6:	d03d      	beq.n	34188d54 <__acle_se_SECURE_SystemCoreClockUpdate+0x94>
34188cd8:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34188cda:	0598      	lsls	r0, r3, #22
34188cdc:	d442      	bmi.n	34188d64 <__acle_se_SECURE_SystemCoreClockUpdate+0xa4>
34188cde:	486a      	ldr	r0, [pc, #424]	@ (34188e88 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
34188ce0:	e02f      	b.n	34188d42 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188ce2:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34188ce6:	d13b      	bne.n	34188d60 <__acle_se_SECURE_SystemCoreClockUpdate+0xa0>
34188ce8:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34188cec:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34188cf0:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34188cf4:	d038      	beq.n	34188d68 <__acle_se_SECURE_SystemCoreClockUpdate+0xa8>
34188cf6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34188cfa:	f000 8087 	beq.w	34188e0c <__acle_se_SECURE_SystemCoreClockUpdate+0x14c>
34188cfe:	2b00      	cmp	r3, #0
34188d00:	d179      	bne.n	34188df6 <__acle_se_SECURE_SystemCoreClockUpdate+0x136>
34188d02:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34188d06:	0119      	lsls	r1, r3, #4
34188d08:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188d0c:	f140 808a 	bpl.w	34188e24 <__acle_se_SECURE_SystemCoreClockUpdate+0x164>
34188d10:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188d14:	f000 809d 	beq.w	34188e52 <__acle_se_SECURE_SystemCoreClockUpdate+0x192>
34188d18:	f200 8090 	bhi.w	34188e3c <__acle_se_SECURE_SystemCoreClockUpdate+0x17c>
34188d1c:	2800      	cmp	r0, #0
34188d1e:	f000 8086 	beq.w	34188e2e <__acle_se_SECURE_SystemCoreClockUpdate+0x16e>
34188d22:	4b58      	ldr	r3, [pc, #352]	@ (34188e84 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188d24:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188d26:	059b      	lsls	r3, r3, #22
34188d28:	f100 80a1 	bmi.w	34188e6e <__acle_se_SECURE_SystemCoreClockUpdate+0x1ae>
34188d2c:	4856      	ldr	r0, [pc, #344]	@ (34188e88 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
34188d2e:	4b55      	ldr	r3, [pc, #340]	@ (34188e84 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188d30:	f8d3 30c4 	ldr.w	r3, [r3, #196]	@ 0xc4
34188d34:	f3c3 4307 	ubfx	r3, r3, #16, #8
34188d38:	3301      	adds	r3, #1
34188d3a:	fbb0 f0f3 	udiv	r0, r0, r3
34188d3e:	e000      	b.n	34188d42 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188d40:	4852      	ldr	r0, [pc, #328]	@ (34188e8c <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188d42:	4b53      	ldr	r3, [pc, #332]	@ (34188e90 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d0>)
34188d44:	6018      	str	r0, [r3, #0]
34188d46:	ec9f 0a10 	vscclrm	{s0-s15, VPR}
34188d4a:	e89f 900e 	clrm	{r1, r2, r3, ip, APSR}
34188d4e:	ecfd cf81 	vldr	FPCXTNS, [sp], #4
34188d52:	4774      	bxns	lr
34188d54:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34188d56:	484f      	ldr	r0, [pc, #316]	@ (34188e94 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188d58:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188d5c:	40d8      	lsrs	r0, r3
34188d5e:	e7f0      	b.n	34188d42 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188d60:	2000      	movs	r0, #0
34188d62:	e7ee      	b.n	34188d42 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188d64:	484c      	ldr	r0, [pc, #304]	@ (34188e98 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188d66:	e7ec      	b.n	34188d42 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188d68:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34188d6c:	0119      	lsls	r1, r3, #4
34188d6e:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188d72:	d4cd      	bmi.n	34188d10 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188d74:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188d78:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188d7c:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188d80:	f3c3 230b 	ubfx	r3, r3, #8, #12
34188d84:	ee07 3a90 	vmov	s15, r3
34188d88:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
34188d8c:	ee06 3a90 	vmov	s13, r3
34188d90:	f3c2 63c2 	ubfx	r3, r2, #27, #3
34188d94:	ee06 3a10 	vmov	s12, r3
34188d98:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188d9c:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188da0:	ee05 ca90 	vmov	s11, ip
34188da4:	ee07 3a10 	vmov	s14, r3
34188da8:	d05e      	beq.n	34188e68 <__acle_se_SECURE_SystemCoreClockUpdate+0x1a8>
34188daa:	d84c      	bhi.n	34188e46 <__acle_se_SECURE_SystemCoreClockUpdate+0x186>
34188dac:	2800      	cmp	r0, #0
34188dae:	d052      	beq.n	34188e56 <__acle_se_SECURE_SystemCoreClockUpdate+0x196>
34188db0:	4b34      	ldr	r3, [pc, #208]	@ (34188e84 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188db2:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188db4:	059a      	lsls	r2, r3, #22
34188db6:	d561      	bpl.n	34188e7c <__acle_se_SECURE_SystemCoreClockUpdate+0x1bc>
34188db8:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188e98 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>
34188dbc:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188dc0:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34188dc4:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34188dc8:	eddf 4a34 	vldr	s9, [pc, #208]	@ 34188e9c <__acle_se_SECURE_SystemCoreClockUpdate+0x1dc>
34188dcc:	eee6 7aa4 	vfma.f32	s15, s13, s9
34188dd0:	eef8 5ae5 	vcvt.f32.s32	s11, s11
34188dd4:	ee67 7a85 	vmul.f32	s15, s15, s10
34188dd8:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34188ddc:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34188de0:	eec7 6aa5 	vdiv.f32	s13, s15, s11
34188de4:	ee26 7a07 	vmul.f32	s14, s12, s14
34188de8:	eec6 7a87 	vdiv.f32	s15, s13, s14
34188dec:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34188df0:	ee17 0a90 	vmov	r0, s15
34188df4:	e79b      	b.n	34188d2e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188df6:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34188dfa:	0119      	lsls	r1, r3, #4
34188dfc:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188e00:	d486      	bmi.n	34188d10 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188e02:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
34188e06:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
34188e0a:	e7b7      	b.n	34188d7c <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188e0c:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34188e10:	0119      	lsls	r1, r3, #4
34188e12:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188e16:	f53f af7b 	bmi.w	34188d10 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188e1a:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
34188e1e:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
34188e22:	e7ab      	b.n	34188d7c <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188e24:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188e28:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
34188e2c:	e7a6      	b.n	34188d7c <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188e2e:	4b15      	ldr	r3, [pc, #84]	@ (34188e84 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188e30:	4818      	ldr	r0, [pc, #96]	@ (34188e94 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188e32:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34188e34:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188e38:	40d8      	lsrs	r0, r3
34188e3a:	e778      	b.n	34188d2e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188e3c:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188e40:	d11a      	bne.n	34188e78 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b8>
34188e42:	4817      	ldr	r0, [pc, #92]	@ (34188ea0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>)
34188e44:	e773      	b.n	34188d2e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188e46:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188e4a:	d112      	bne.n	34188e72 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b2>
34188e4c:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188ea0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>
34188e50:	e7b4      	b.n	34188dbc <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188e52:	480e      	ldr	r0, [pc, #56]	@ (34188e8c <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188e54:	e76b      	b.n	34188d2e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188e56:	4a0b      	ldr	r2, [pc, #44]	@ (34188e84 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188e58:	4b0e      	ldr	r3, [pc, #56]	@ (34188e94 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188e5a:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188e5c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188e60:	40d3      	lsrs	r3, r2
34188e62:	ee05 3a10 	vmov	s10, r3
34188e66:	e7a9      	b.n	34188dbc <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188e68:	ed9f 5a08 	vldr	s10, [pc, #32]	@ 34188e8c <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>
34188e6c:	e7a6      	b.n	34188dbc <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188e6e:	480a      	ldr	r0, [pc, #40]	@ (34188e98 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188e70:	e75d      	b.n	34188d2e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188e72:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 34188ea4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e4>
34188e76:	e7a3      	b.n	34188dc0 <__acle_se_SECURE_SystemCoreClockUpdate+0x100>
34188e78:	2000      	movs	r0, #0
34188e7a:	e758      	b.n	34188d2e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188e7c:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188e88 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>
34188e80:	e79c      	b.n	34188dbc <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188e82:	bf00      	nop
34188e84:	56028000 	.word	0x56028000
34188e88:	003d0900 	.word	0x003d0900
34188e8c:	02dc6c00 	.word	0x02dc6c00
34188e90:	341c7808 	.word	0x341c7808
34188e94:	03d09000 	.word	0x03d09000
34188e98:	00f42400 	.word	0x00f42400
34188e9c:	33800000 	.word	0x33800000
34188ea0:	00bb8000 	.word	0x00bb8000
34188ea4:	00000000 	.word	0x00000000

34188ea8 <Reset_Handler>:
34188ea8:	480f      	ldr	r0, [pc, #60]	@ (34188ee8 <LoopForever+0x4>)
34188eaa:	f380 880a 	msr	MSPLIM, r0
34188eae:	480f      	ldr	r0, [pc, #60]	@ (34188eec <LoopForever+0x8>)
34188eb0:	4685      	mov	sp, r0
34188eb2:	f7ff fd59 	bl	34188968 <SystemInit>
34188eb6:	480e      	ldr	r0, [pc, #56]	@ (34188ef0 <LoopForever+0xc>)
34188eb8:	490e      	ldr	r1, [pc, #56]	@ (34188ef4 <LoopForever+0x10>)
34188eba:	4a0f      	ldr	r2, [pc, #60]	@ (34188ef8 <LoopForever+0x14>)
34188ebc:	2300      	movs	r3, #0
34188ebe:	e002      	b.n	34188ec6 <LoopCopyDataInit>

34188ec0 <CopyDataInit>:
34188ec0:	58d4      	ldr	r4, [r2, r3]
34188ec2:	50c4      	str	r4, [r0, r3]
34188ec4:	3304      	adds	r3, #4

34188ec6 <LoopCopyDataInit>:
34188ec6:	18c4      	adds	r4, r0, r3
34188ec8:	428c      	cmp	r4, r1
34188eca:	d3f9      	bcc.n	34188ec0 <CopyDataInit>
34188ecc:	4a0b      	ldr	r2, [pc, #44]	@ (34188efc <LoopForever+0x18>)
34188ece:	4c0c      	ldr	r4, [pc, #48]	@ (34188f00 <LoopForever+0x1c>)
34188ed0:	2300      	movs	r3, #0
34188ed2:	e001      	b.n	34188ed8 <LoopFillZerobss>

34188ed4 <FillZerobss>:
34188ed4:	6013      	str	r3, [r2, #0]
34188ed6:	3204      	adds	r2, #4

34188ed8 <LoopFillZerobss>:
34188ed8:	42a2      	cmp	r2, r4
34188eda:	d3fb      	bcc.n	34188ed4 <FillZerobss>
34188edc:	f001 f820 	bl	34189f20 <__libc_init_array>
34188ee0:	f7f8 f87a 	bl	34180fd8 <main>

34188ee4 <LoopForever>:
34188ee4:	e7fe      	b.n	34188ee4 <LoopForever>
34188ee6:	0000      	.short	0x0000
34188ee8:	341fe000 	.word	0x341fe000
34188eec:	34200000 	.word	0x34200000
34188ef0:	341c0000 	.word	0x341c0000
34188ef4:	341c79d4 	.word	0x341c79d4
34188ef8:	3418c034 	.word	0x3418c034
34188efc:	341c79d8 	.word	0x341c79d8
34188f00:	341d4300 	.word	0x341d4300

34188f04 <ADC1_2_IRQHandler>:
34188f04:	e7fe      	b.n	34188f04 <ADC1_2_IRQHandler>
	...

34188f08 <arm_add_f16>:
34188f08:	b570      	push	{r4, r5, r6, lr}
34188f0a:	08de      	lsrs	r6, r3, #3
34188f0c:	d014      	beq.n	34188f38 <arm_add_f16+0x30>
34188f0e:	4615      	mov	r5, r2
34188f10:	460c      	mov	r4, r1
34188f12:	4684      	mov	ip, r0
34188f14:	f046 e001 	dls	lr, r6
34188f18:	ecbc 7e88 	vldrh.u16	q3, [ip], #16
34188f1c:	ecb4 5e88 	vldrh.u16	q2, [r4], #16
34188f20:	ef16 6d44 	vadd.f16	q3, q3, q2
34188f24:	eca5 7e88 	vstrh.16	q3, [r5], #16
34188f28:	f00f c00b 	le	lr, 34188f18 <arm_add_f16+0x10>
34188f2c:	eb02 1206 	add.w	r2, r2, r6, lsl #4
34188f30:	eb01 1106 	add.w	r1, r1, r6, lsl #4
34188f34:	eb00 1006 	add.w	r0, r0, r6, lsl #4
34188f38:	f013 0307 	ands.w	r3, r3, #7
34188f3c:	d00b      	beq.n	34188f56 <arm_add_f16+0x4e>
34188f3e:	ed90 7e80 	vldrh.u16	q3, [r0, #0]
34188f42:	ed91 5e80 	vldrh.u16	q2, [r1, #0]
34188f46:	f013 e801 	vctp.16	r3
34188f4a:	ef16 6d44 	vadd.f16	q3, q3, q2
34188f4e:	fe71 0f4d 	vpst
34188f52:	ed82 7e80 	vstrht.16	q3, [r2, #0]
34188f56:	bd70      	pop	{r4, r5, r6, pc}

34188f58 <arm_add_f32>:
34188f58:	b570      	push	{r4, r5, r6, lr}
34188f5a:	089e      	lsrs	r6, r3, #2
34188f5c:	d014      	beq.n	34188f88 <arm_add_f32+0x30>
34188f5e:	4615      	mov	r5, r2
34188f60:	460c      	mov	r4, r1
34188f62:	4684      	mov	ip, r0
34188f64:	f046 e001 	dls	lr, r6
34188f68:	ecbc 7f04 	vldrw.u32	q3, [ip], #16
34188f6c:	ecb4 5f04 	vldrw.u32	q2, [r4], #16
34188f70:	ef06 6d44 	vadd.f32	q3, q3, q2
34188f74:	eca5 7f04 	vstrw.32	q3, [r5], #16
34188f78:	f00f c00b 	le	lr, 34188f68 <arm_add_f32+0x10>
34188f7c:	eb02 1206 	add.w	r2, r2, r6, lsl #4
34188f80:	eb01 1106 	add.w	r1, r1, r6, lsl #4
34188f84:	eb00 1006 	add.w	r0, r0, r6, lsl #4
34188f88:	f013 0303 	ands.w	r3, r3, #3
34188f8c:	d00b      	beq.n	34188fa6 <arm_add_f32+0x4e>
34188f8e:	ed90 7f00 	vldrw.u32	q3, [r0, #0]
34188f92:	ed91 5f00 	vldrw.u32	q2, [r1, #0]
34188f96:	f023 e801 	vctp.32	r3
34188f9a:	ef06 6d44 	vadd.f32	q3, q3, q2
34188f9e:	fe71 0f4d 	vpst
34188fa2:	ed82 7f00 	vstrwt.32	q3, [r2, #0]
34188fa6:	bd70      	pop	{r4, r5, r6, pc}

34188fa8 <arm_scale_f16>:
34188fa8:	b530      	push	{r4, r5, lr}
34188faa:	08d5      	lsrs	r5, r2, #3
34188fac:	ee10 4910 	vmov.f16	r4, s0
34188fb0:	d00f      	beq.n	34188fd2 <arm_scale_f16+0x2a>
34188fb2:	468c      	mov	ip, r1
34188fb4:	4603      	mov	r3, r0
34188fb6:	f045 e001 	dls	lr, r5
34188fba:	ecb3 7e88 	vldrh.u16	q3, [r3], #16
34188fbe:	fe37 6e64 	vmul.f16	q3, q3, r4
34188fc2:	ecac 7e88 	vstrh.16	q3, [ip], #16
34188fc6:	f00f c009 	le	lr, 34188fba <arm_scale_f16+0x12>
34188fca:	eb01 1105 	add.w	r1, r1, r5, lsl #4
34188fce:	eb00 1005 	add.w	r0, r0, r5, lsl #4
34188fd2:	f012 0207 	ands.w	r2, r2, #7
34188fd6:	d009      	beq.n	34188fec <arm_scale_f16+0x44>
34188fd8:	ed90 7e80 	vldrh.u16	q3, [r0, #0]
34188fdc:	f012 e801 	vctp.16	r2
34188fe0:	fe37 6e64 	vmul.f16	q3, q3, r4
34188fe4:	fe71 0f4d 	vpst
34188fe8:	ed81 7e80 	vstrht.16	q3, [r1, #0]
34188fec:	bd30      	pop	{r4, r5, pc}
34188fee:	bf00      	nop

34188ff0 <arm_scale_f32>:
34188ff0:	b530      	push	{r4, r5, lr}
34188ff2:	0895      	lsrs	r5, r2, #2
34188ff4:	ee10 4a10 	vmov	r4, s0
34188ff8:	d00f      	beq.n	3418901a <arm_scale_f32+0x2a>
34188ffa:	468c      	mov	ip, r1
34188ffc:	4603      	mov	r3, r0
34188ffe:	f045 e001 	dls	lr, r5
34189002:	ecb3 7f04 	vldrw.u32	q3, [r3], #16
34189006:	ee37 6e64 	vmul.f32	q3, q3, r4
3418900a:	ecac 7f04 	vstrw.32	q3, [ip], #16
3418900e:	f00f c009 	le	lr, 34189002 <arm_scale_f32+0x12>
34189012:	eb01 1105 	add.w	r1, r1, r5, lsl #4
34189016:	eb00 1005 	add.w	r0, r0, r5, lsl #4
3418901a:	f012 0203 	ands.w	r2, r2, #3
3418901e:	d009      	beq.n	34189034 <arm_scale_f32+0x44>
34189020:	ed90 7f00 	vldrw.u32	q3, [r0, #0]
34189024:	f022 e801 	vctp.32	r2
34189028:	ee37 6e64 	vmul.f32	q3, q3, r4
3418902c:	fe71 0f4d 	vpst
34189030:	ed81 7f00 	vstrwt.32	q3, [r1, #0]
34189034:	bd30      	pop	{r4, r5, pc}
34189036:	bf00      	nop

34189038 <arm_euclidean_distance_f16>:
34189038:	f240 0300 	movw	r3, #0
3418903c:	b510      	push	{r4, lr}
3418903e:	08d4      	lsrs	r4, r2, #3
34189040:	eea4 3b30 	vdup.16	q2, r3
34189044:	d011      	beq.n	3418906a <arm_euclidean_distance_f16+0x32>
34189046:	468c      	mov	ip, r1
34189048:	4603      	mov	r3, r0
3418904a:	f044 e001 	dls	lr, r4
3418904e:	ecb3 7e88 	vldrh.u16	q3, [r3], #16
34189052:	ecbc 3e88 	vldrh.u16	q1, [ip], #16
34189056:	ef36 6d42 	vsub.f16	q3, q3, q1
3418905a:	ef16 4c56 	vfma.f16	q2, q3, q3
3418905e:	f00f c00b 	le	lr, 3418904e <arm_euclidean_distance_f16+0x16>
34189062:	eb01 1104 	add.w	r1, r1, r4, lsl #4
34189066:	eb00 1004 	add.w	r0, r0, r4, lsl #4
3418906a:	f012 0207 	ands.w	r2, r2, #7
3418906e:	d00f      	beq.n	34189090 <arm_euclidean_distance_f16+0x58>
34189070:	f012 e801 	vctp.16	r2
34189074:	fe71 0f4d 	vpst
34189078:	ed90 7e80 	vldrht.u16	q3, [r0, #0]
3418907c:	fe71 0f4d 	vpst
34189080:	ed91 3e80 	vldrht.u16	q1, [r1, #0]
34189084:	ef36 6d42 	vsub.f16	q3, q3, q1
34189088:	fe71 0f4d 	vpst
3418908c:	ef16 4c56 	vfmat.f16	q2, q3, q3
34189090:	ffb4 60c4 	vrev32.16	q3, q2
34189094:	ef16 4d44 	vadd.f16	q2, q3, q2
34189098:	ffb8 6044 	vrev64.32	q3, q2
3418909c:	ef16 6d44 	vadd.f16	q3, q3, q2
341890a0:	ee97 3b30 	vmov.u16	r3, d7[0]
341890a4:	eeb0 0a46 	vmov.f32	s0, s12
341890a8:	ee07 3990 	vmov.f16	s15, r3
341890ac:	ee30 0927 	vadd.f16	s0, s0, s15
341890b0:	eeb2 0a40 	vcvtb.f32.f16	s0, s0
341890b4:	eeb5 0ac0 	vcmpe.f32	s0, #0.0
341890b8:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341890bc:	db04      	blt.n	341890c8 <arm_euclidean_distance_f16+0x90>
341890be:	eeb1 0ac0 	vsqrt.f32	s0, s0
341890c2:	eeb3 0a40 	vcvtb.f16.f32	s0, s0
341890c6:	bd10      	pop	{r4, pc}
341890c8:	f240 0300 	movw	r3, #0
341890cc:	ee00 3910 	vmov.f16	s0, r3
341890d0:	bd10      	pop	{r4, pc}
341890d2:	bf00      	nop

341890d4 <arm_euclidean_distance_f32>:
341890d4:	2300      	movs	r3, #0
341890d6:	b510      	push	{r4, lr}
341890d8:	0894      	lsrs	r4, r2, #2
341890da:	eea4 3b10 	vdup.32	q2, r3
341890de:	d011      	beq.n	34189104 <arm_euclidean_distance_f32+0x30>
341890e0:	468c      	mov	ip, r1
341890e2:	4603      	mov	r3, r0
341890e4:	f044 e001 	dls	lr, r4
341890e8:	ecb3 7f04 	vldrw.u32	q3, [r3], #16
341890ec:	ecbc 3f04 	vldrw.u32	q1, [ip], #16
341890f0:	ef26 6d42 	vsub.f32	q3, q3, q1
341890f4:	ef06 4c56 	vfma.f32	q2, q3, q3
341890f8:	f00f c00b 	le	lr, 341890e8 <arm_euclidean_distance_f32+0x14>
341890fc:	eb01 1104 	add.w	r1, r1, r4, lsl #4
34189100:	eb00 1004 	add.w	r0, r0, r4, lsl #4
34189104:	f012 0203 	ands.w	r2, r2, #3
34189108:	d00f      	beq.n	3418912a <arm_euclidean_distance_f32+0x56>
3418910a:	f022 e801 	vctp.32	r2
3418910e:	fe71 0f4d 	vpst
34189112:	ed90 7f00 	vldrwt.u32	q3, [r0, #0]
34189116:	fe71 0f4d 	vpst
3418911a:	ed91 3f00 	vldrwt.u32	q1, [r1, #0]
3418911e:	ef26 6d42 	vsub.f32	q3, q3, q1
34189122:	fe71 0f4d 	vpst
34189126:	ef06 4c56 	vfmat.f32	q2, q3, q3
3418912a:	ee34 1b10 	vmov.32	r1, d4[1]
3418912e:	ee15 2b10 	vmov.32	r2, d5[0]
34189132:	ee07 1a90 	vmov	s15, r1
34189136:	ee35 3b10 	vmov.32	r3, d5[1]
3418913a:	ee34 0a27 	vadd.f32	s0, s8, s15
3418913e:	ee07 2a90 	vmov	s15, r2
34189142:	ee30 0a27 	vadd.f32	s0, s0, s15
34189146:	ee07 3a90 	vmov	s15, r3
3418914a:	ee30 0a27 	vadd.f32	s0, s0, s15
3418914e:	eeb5 0ac0 	vcmpe.f32	s0, #0.0
34189152:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189156:	db02      	blt.n	3418915e <arm_euclidean_distance_f32+0x8a>
34189158:	eeb1 0ac0 	vsqrt.f32	s0, s0
3418915c:	bd10      	pop	{r4, pc}
3418915e:	ed9f 0a01 	vldr	s0, [pc, #4]	@ 34189164 <arm_euclidean_distance_f32+0x90>
34189162:	bd10      	pop	{r4, pc}
34189164:	00000000 	.word	0x00000000

34189168 <arm_fill_f16>:
34189168:	ee10 3910 	vmov.f16	r3, s0
3418916c:	b500      	push	{lr}
3418916e:	f011 e001 	dlstp.16	lr, r1
34189172:	eea6 3b30 	vdup.16	q3, r3
34189176:	eca0 7e88 	vstrh.16	q3, [r0], #16
3418917a:	f01f c007 	letp	lr, 34189172 <arm_fill_f16+0xa>
3418917e:	bd00      	pop	{pc}

34189180 <arm_fill_f32>:
34189180:	ea5f 0c91 	movs.w	ip, r1, lsr #2
34189184:	ee10 2a10 	vmov	r2, s0
34189188:	d016      	beq.n	341891b8 <arm_fill_f32+0x38>
3418918a:	b500      	push	{lr}
3418918c:	4603      	mov	r3, r0
3418918e:	eea6 2b10 	vdup.32	q3, r2
34189192:	f04c e001 	dls	lr, ip
34189196:	eca3 7f04 	vstrw.32	q3, [r3], #16
3418919a:	f00f c005 	le	lr, 34189196 <arm_fill_f32+0x16>
3418919e:	f011 0103 	ands.w	r1, r1, #3
341891a2:	eb00 100c 	add.w	r0, r0, ip, lsl #4
341891a6:	d006      	beq.n	341891b6 <arm_fill_f32+0x36>
341891a8:	2901      	cmp	r1, #1
341891aa:	6002      	str	r2, [r0, #0]
341891ac:	d003      	beq.n	341891b6 <arm_fill_f32+0x36>
341891ae:	2902      	cmp	r1, #2
341891b0:	6042      	str	r2, [r0, #4]
341891b2:	bf18      	it	ne
341891b4:	6082      	strne	r2, [r0, #8]
341891b6:	bd00      	pop	{pc}
341891b8:	f011 0103 	ands.w	r1, r1, #3
341891bc:	d00a      	beq.n	341891d4 <arm_fill_f32+0x54>
341891be:	2901      	cmp	r1, #1
341891c0:	ed80 0a00 	vstr	s0, [r0]
341891c4:	d006      	beq.n	341891d4 <arm_fill_f32+0x54>
341891c6:	2902      	cmp	r1, #2
341891c8:	ed80 0a01 	vstr	s0, [r0, #4]
341891cc:	d002      	beq.n	341891d4 <arm_fill_f32+0x54>
341891ce:	ed80 0a02 	vstr	s0, [r0, #8]
341891d2:	4770      	bx	lr
341891d4:	4770      	bx	lr
341891d6:	bf00      	nop

341891d8 <__cvt>:
341891d8:	b5f0      	push	{r4, r5, r6, r7, lr}
341891da:	ed2d 8b02 	vpush	{d8}
341891de:	eeb0 8b40 	vmov.f64	d8, d0
341891e2:	b085      	sub	sp, #20
341891e4:	4617      	mov	r7, r2
341891e6:	460c      	mov	r4, r1
341891e8:	9d0d      	ldr	r5, [sp, #52]	@ 0x34
341891ea:	ee18 2a90 	vmov	r2, s17
341891ee:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
341891f0:	f025 0520 	bic.w	r5, r5, #32
341891f4:	2a00      	cmp	r2, #0
341891f6:	bfb6      	itet	lt
341891f8:	222d      	movlt	r2, #45	@ 0x2d
341891fa:	2200      	movge	r2, #0
341891fc:	eeb1 8b40 	vneglt.f64	d8, d0
34189200:	2d46      	cmp	r5, #70	@ 0x46
34189202:	701a      	strb	r2, [r3, #0]
34189204:	d004      	beq.n	34189210 <__cvt+0x38>
34189206:	2d45      	cmp	r5, #69	@ 0x45
34189208:	d100      	bne.n	3418920c <__cvt+0x34>
3418920a:	3401      	adds	r4, #1
3418920c:	2102      	movs	r1, #2
3418920e:	e000      	b.n	34189212 <__cvt+0x3a>
34189210:	2103      	movs	r1, #3
34189212:	ab03      	add	r3, sp, #12
34189214:	eeb0 0b48 	vmov.f64	d0, d8
34189218:	4622      	mov	r2, r4
3418921a:	9301      	str	r3, [sp, #4]
3418921c:	ab02      	add	r3, sp, #8
3418921e:	9300      	str	r3, [sp, #0]
34189220:	4633      	mov	r3, r6
34189222:	f000 ff4d 	bl	3418a0c0 <_dtoa_r>
34189226:	2d47      	cmp	r5, #71	@ 0x47
34189228:	d114      	bne.n	34189254 <__cvt+0x7c>
3418922a:	07fb      	lsls	r3, r7, #31
3418922c:	d50a      	bpl.n	34189244 <__cvt+0x6c>
3418922e:	1902      	adds	r2, r0, r4
34189230:	eeb5 8b40 	vcmp.f64	d8, #0.0
34189234:	2130      	movs	r1, #48	@ 0x30
34189236:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418923a:	bf08      	it	eq
3418923c:	9203      	streq	r2, [sp, #12]
3418923e:	9b03      	ldr	r3, [sp, #12]
34189240:	4293      	cmp	r3, r2
34189242:	d319      	bcc.n	34189278 <__cvt+0xa0>
34189244:	9b03      	ldr	r3, [sp, #12]
34189246:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34189248:	1a1b      	subs	r3, r3, r0
3418924a:	6013      	str	r3, [r2, #0]
3418924c:	b005      	add	sp, #20
3418924e:	ecbd 8b02 	vpop	{d8}
34189252:	bdf0      	pop	{r4, r5, r6, r7, pc}
34189254:	2d46      	cmp	r5, #70	@ 0x46
34189256:	eb00 0204 	add.w	r2, r0, r4
3418925a:	d1e9      	bne.n	34189230 <__cvt+0x58>
3418925c:	7803      	ldrb	r3, [r0, #0]
3418925e:	2b30      	cmp	r3, #48	@ 0x30
34189260:	d107      	bne.n	34189272 <__cvt+0x9a>
34189262:	eeb5 8b40 	vcmp.f64	d8, #0.0
34189266:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418926a:	bf1c      	itt	ne
3418926c:	f1c4 0401 	rsbne	r4, r4, #1
34189270:	6034      	strne	r4, [r6, #0]
34189272:	6833      	ldr	r3, [r6, #0]
34189274:	441a      	add	r2, r3
34189276:	e7db      	b.n	34189230 <__cvt+0x58>
34189278:	1c5c      	adds	r4, r3, #1
3418927a:	9403      	str	r4, [sp, #12]
3418927c:	7019      	strb	r1, [r3, #0]
3418927e:	e7de      	b.n	3418923e <__cvt+0x66>

34189280 <__exponent>:
34189280:	b5f7      	push	{r0, r1, r2, r4, r5, r6, r7, lr}
34189282:	2900      	cmp	r1, #0
34189284:	7002      	strb	r2, [r0, #0]
34189286:	bfba      	itte	lt
34189288:	4249      	neglt	r1, r1
3418928a:	232d      	movlt	r3, #45	@ 0x2d
3418928c:	232b      	movge	r3, #43	@ 0x2b
3418928e:	2909      	cmp	r1, #9
34189290:	7043      	strb	r3, [r0, #1]
34189292:	dd28      	ble.n	341892e6 <__exponent+0x66>
34189294:	f10d 0407 	add.w	r4, sp, #7
34189298:	270a      	movs	r7, #10
3418929a:	4625      	mov	r5, r4
3418929c:	4622      	mov	r2, r4
3418929e:	3c01      	subs	r4, #1
341892a0:	fbb1 f6f7 	udiv	r6, r1, r7
341892a4:	fb07 1316 	mls	r3, r7, r6, r1
341892a8:	3330      	adds	r3, #48	@ 0x30
341892aa:	f802 3c01 	strb.w	r3, [r2, #-1]
341892ae:	460b      	mov	r3, r1
341892b0:	4631      	mov	r1, r6
341892b2:	2b63      	cmp	r3, #99	@ 0x63
341892b4:	dcf2      	bgt.n	3418929c <__exponent+0x1c>
341892b6:	3130      	adds	r1, #48	@ 0x30
341892b8:	1e93      	subs	r3, r2, #2
341892ba:	f804 1c01 	strb.w	r1, [r4, #-1]
341892be:	1c41      	adds	r1, r0, #1
341892c0:	461c      	mov	r4, r3
341892c2:	42ab      	cmp	r3, r5
341892c4:	d30a      	bcc.n	341892dc <__exponent+0x5c>
341892c6:	f10d 0309 	add.w	r3, sp, #9
341892ca:	1a9b      	subs	r3, r3, r2
341892cc:	1c82      	adds	r2, r0, #2
341892ce:	42a5      	cmp	r5, r4
341892d0:	bf38      	it	cc
341892d2:	2300      	movcc	r3, #0
341892d4:	4413      	add	r3, r2
341892d6:	1a18      	subs	r0, r3, r0
341892d8:	b003      	add	sp, #12
341892da:	bdf0      	pop	{r4, r5, r6, r7, pc}
341892dc:	f813 6b01 	ldrb.w	r6, [r3], #1
341892e0:	f801 6f01 	strb.w	r6, [r1, #1]!
341892e4:	e7ed      	b.n	341892c2 <__exponent+0x42>
341892e6:	2330      	movs	r3, #48	@ 0x30
341892e8:	3130      	adds	r1, #48	@ 0x30
341892ea:	7083      	strb	r3, [r0, #2]
341892ec:	1d03      	adds	r3, r0, #4
341892ee:	70c1      	strb	r1, [r0, #3]
341892f0:	e7f1      	b.n	341892d6 <__exponent+0x56>
341892f2:	0000      	movs	r0, r0
341892f4:	0000      	movs	r0, r0
	...

341892f8 <_printf_float>:
341892f8:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341892fc:	b08d      	sub	sp, #52	@ 0x34
341892fe:	460c      	mov	r4, r1
34189300:	4616      	mov	r6, r2
34189302:	461f      	mov	r7, r3
34189304:	f8dd 8058 	ldr.w	r8, [sp, #88]	@ 0x58
34189308:	4605      	mov	r5, r0
3418930a:	f000 fdb9 	bl	34189e80 <_localeconv_r>
3418930e:	f8d0 b000 	ldr.w	fp, [r0]
34189312:	4658      	mov	r0, fp
34189314:	f7f7 fbfc 	bl	34180b10 <strlen>
34189318:	2300      	movs	r3, #0
3418931a:	f894 9018 	ldrb.w	r9, [r4, #24]
3418931e:	930a      	str	r3, [sp, #40]	@ 0x28
34189320:	f8d8 3000 	ldr.w	r3, [r8]
34189324:	6822      	ldr	r2, [r4, #0]
34189326:	3307      	adds	r3, #7
34189328:	9005      	str	r0, [sp, #20]
3418932a:	f023 0307 	bic.w	r3, r3, #7
3418932e:	ecb3 0b02 	vldmia	r3!, {d0}
34189332:	ed9f 7b99 	vldr	d7, [pc, #612]	@ 34189598 <_printf_float+0x2a0>
34189336:	eeb0 6bc0 	vabs.f64	d6, d0
3418933a:	f8c8 3000 	str.w	r3, [r8]
3418933e:	ed84 0b12 	vstr	d0, [r4, #72]	@ 0x48
34189342:	eeb4 6b47 	vcmp.f64	d6, d7
34189346:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418934a:	dd24      	ble.n	34189396 <_printf_float+0x9e>
3418934c:	eeb5 0bc0 	vcmpe.f64	d0, #0.0
34189350:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189354:	d502      	bpl.n	3418935c <_printf_float+0x64>
34189356:	232d      	movs	r3, #45	@ 0x2d
34189358:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
3418935c:	4990      	ldr	r1, [pc, #576]	@ (341895a0 <_printf_float+0x2a8>)
3418935e:	4b91      	ldr	r3, [pc, #580]	@ (341895a4 <_printf_float+0x2ac>)
34189360:	f1b9 0f47 	cmp.w	r9, #71	@ 0x47
34189364:	bf8c      	ite	hi
34189366:	4688      	movhi	r8, r1
34189368:	4698      	movls	r8, r3
3418936a:	f022 0204 	bic.w	r2, r2, #4
3418936e:	2303      	movs	r3, #3
34189370:	f04f 0a00 	mov.w	sl, #0
34189374:	6022      	str	r2, [r4, #0]
34189376:	6123      	str	r3, [r4, #16]
34189378:	4633      	mov	r3, r6
3418937a:	aa0b      	add	r2, sp, #44	@ 0x2c
3418937c:	4621      	mov	r1, r4
3418937e:	4628      	mov	r0, r5
34189380:	9700      	str	r7, [sp, #0]
34189382:	f000 f9d3 	bl	3418972c <_printf_common>
34189386:	3001      	adds	r0, #1
34189388:	f040 8089 	bne.w	3418949e <_printf_float+0x1a6>
3418938c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189390:	b00d      	add	sp, #52	@ 0x34
34189392:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34189396:	eeb4 0b40 	vcmp.f64	d0, d0
3418939a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418939e:	d709      	bvc.n	341893b4 <_printf_float+0xbc>
341893a0:	ee10 3a90 	vmov	r3, s1
341893a4:	4980      	ldr	r1, [pc, #512]	@ (341895a8 <_printf_float+0x2b0>)
341893a6:	2b00      	cmp	r3, #0
341893a8:	bfbc      	itt	lt
341893aa:	232d      	movlt	r3, #45	@ 0x2d
341893ac:	f884 3043 	strblt.w	r3, [r4, #67]	@ 0x43
341893b0:	4b7e      	ldr	r3, [pc, #504]	@ (341895ac <_printf_float+0x2b4>)
341893b2:	e7d5      	b.n	34189360 <_printf_float+0x68>
341893b4:	6863      	ldr	r3, [r4, #4]
341893b6:	f009 0adf 	and.w	sl, r9, #223	@ 0xdf
341893ba:	1c59      	adds	r1, r3, #1
341893bc:	d139      	bne.n	34189432 <_printf_float+0x13a>
341893be:	2306      	movs	r3, #6
341893c0:	6063      	str	r3, [r4, #4]
341893c2:	f442 6280 	orr.w	r2, r2, #1024	@ 0x400
341893c6:	2300      	movs	r3, #0
341893c8:	4628      	mov	r0, r5
341893ca:	6022      	str	r2, [r4, #0]
341893cc:	9303      	str	r3, [sp, #12]
341893ce:	ab0a      	add	r3, sp, #40	@ 0x28
341893d0:	e9cd 9301 	strd	r9, r3, [sp, #4]
341893d4:	ab09      	add	r3, sp, #36	@ 0x24
341893d6:	9300      	str	r3, [sp, #0]
341893d8:	f10d 0323 	add.w	r3, sp, #35	@ 0x23
341893dc:	6861      	ldr	r1, [r4, #4]
341893de:	f7ff fefb 	bl	341891d8 <__cvt>
341893e2:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
341893e6:	4680      	mov	r8, r0
341893e8:	9909      	ldr	r1, [sp, #36]	@ 0x24
341893ea:	d129      	bne.n	34189440 <_printf_float+0x148>
341893ec:	1cc8      	adds	r0, r1, #3
341893ee:	db02      	blt.n	341893f6 <_printf_float+0xfe>
341893f0:	6863      	ldr	r3, [r4, #4]
341893f2:	428b      	cmp	r3, r1
341893f4:	da41      	bge.n	3418947a <_printf_float+0x182>
341893f6:	f1a9 0902 	sub.w	r9, r9, #2
341893fa:	fa5f f989 	uxtb.w	r9, r9
341893fe:	3901      	subs	r1, #1
34189400:	464a      	mov	r2, r9
34189402:	f104 0050 	add.w	r0, r4, #80	@ 0x50
34189406:	9109      	str	r1, [sp, #36]	@ 0x24
34189408:	f7ff ff3a 	bl	34189280 <__exponent>
3418940c:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
3418940e:	4682      	mov	sl, r0
34189410:	1813      	adds	r3, r2, r0
34189412:	2a01      	cmp	r2, #1
34189414:	6123      	str	r3, [r4, #16]
34189416:	dc02      	bgt.n	3418941e <_printf_float+0x126>
34189418:	6822      	ldr	r2, [r4, #0]
3418941a:	07d2      	lsls	r2, r2, #31
3418941c:	d501      	bpl.n	34189422 <_printf_float+0x12a>
3418941e:	3301      	adds	r3, #1
34189420:	6123      	str	r3, [r4, #16]
34189422:	f89d 3023 	ldrb.w	r3, [sp, #35]	@ 0x23
34189426:	2b00      	cmp	r3, #0
34189428:	d0a6      	beq.n	34189378 <_printf_float+0x80>
3418942a:	232d      	movs	r3, #45	@ 0x2d
3418942c:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189430:	e7a2      	b.n	34189378 <_printf_float+0x80>
34189432:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
34189436:	d1c4      	bne.n	341893c2 <_printf_float+0xca>
34189438:	2b00      	cmp	r3, #0
3418943a:	d1c2      	bne.n	341893c2 <_printf_float+0xca>
3418943c:	2301      	movs	r3, #1
3418943e:	e7bf      	b.n	341893c0 <_printf_float+0xc8>
34189440:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
34189444:	d9db      	bls.n	341893fe <_printf_float+0x106>
34189446:	f1b9 0f66 	cmp.w	r9, #102	@ 0x66
3418944a:	d118      	bne.n	3418947e <_printf_float+0x186>
3418944c:	2900      	cmp	r1, #0
3418944e:	6863      	ldr	r3, [r4, #4]
34189450:	dd0b      	ble.n	3418946a <_printf_float+0x172>
34189452:	6121      	str	r1, [r4, #16]
34189454:	b913      	cbnz	r3, 3418945c <_printf_float+0x164>
34189456:	6822      	ldr	r2, [r4, #0]
34189458:	07d0      	lsls	r0, r2, #31
3418945a:	d502      	bpl.n	34189462 <_printf_float+0x16a>
3418945c:	3301      	adds	r3, #1
3418945e:	440b      	add	r3, r1
34189460:	6123      	str	r3, [r4, #16]
34189462:	f04f 0a00 	mov.w	sl, #0
34189466:	65a1      	str	r1, [r4, #88]	@ 0x58
34189468:	e7db      	b.n	34189422 <_printf_float+0x12a>
3418946a:	b913      	cbnz	r3, 34189472 <_printf_float+0x17a>
3418946c:	6822      	ldr	r2, [r4, #0]
3418946e:	07d2      	lsls	r2, r2, #31
34189470:	d501      	bpl.n	34189476 <_printf_float+0x17e>
34189472:	3302      	adds	r3, #2
34189474:	e7f4      	b.n	34189460 <_printf_float+0x168>
34189476:	2301      	movs	r3, #1
34189478:	e7f2      	b.n	34189460 <_printf_float+0x168>
3418947a:	f04f 0967 	mov.w	r9, #103	@ 0x67
3418947e:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34189480:	428b      	cmp	r3, r1
34189482:	dc05      	bgt.n	34189490 <_printf_float+0x198>
34189484:	6823      	ldr	r3, [r4, #0]
34189486:	6121      	str	r1, [r4, #16]
34189488:	07d8      	lsls	r0, r3, #31
3418948a:	d5ea      	bpl.n	34189462 <_printf_float+0x16a>
3418948c:	1c4b      	adds	r3, r1, #1
3418948e:	e7e7      	b.n	34189460 <_printf_float+0x168>
34189490:	2900      	cmp	r1, #0
34189492:	bfd4      	ite	le
34189494:	f1c1 0202 	rsble	r2, r1, #2
34189498:	2201      	movgt	r2, #1
3418949a:	4413      	add	r3, r2
3418949c:	e7e0      	b.n	34189460 <_printf_float+0x168>
3418949e:	6823      	ldr	r3, [r4, #0]
341894a0:	055a      	lsls	r2, r3, #21
341894a2:	d407      	bmi.n	341894b4 <_printf_float+0x1bc>
341894a4:	6923      	ldr	r3, [r4, #16]
341894a6:	4642      	mov	r2, r8
341894a8:	4631      	mov	r1, r6
341894aa:	4628      	mov	r0, r5
341894ac:	47b8      	blx	r7
341894ae:	3001      	adds	r0, #1
341894b0:	d12a      	bne.n	34189508 <_printf_float+0x210>
341894b2:	e76b      	b.n	3418938c <_printf_float+0x94>
341894b4:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
341894b8:	f240 80e2 	bls.w	34189680 <_printf_float+0x388>
341894bc:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
341894c0:	eeb5 7b40 	vcmp.f64	d7, #0.0
341894c4:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341894c8:	d133      	bne.n	34189532 <_printf_float+0x23a>
341894ca:	2301      	movs	r3, #1
341894cc:	4a38      	ldr	r2, [pc, #224]	@ (341895b0 <_printf_float+0x2b8>)
341894ce:	4631      	mov	r1, r6
341894d0:	4628      	mov	r0, r5
341894d2:	47b8      	blx	r7
341894d4:	3001      	adds	r0, #1
341894d6:	f43f af59 	beq.w	3418938c <_printf_float+0x94>
341894da:	e9dd 3809 	ldrd	r3, r8, [sp, #36]	@ 0x24
341894de:	4543      	cmp	r3, r8
341894e0:	db02      	blt.n	341894e8 <_printf_float+0x1f0>
341894e2:	6823      	ldr	r3, [r4, #0]
341894e4:	07d8      	lsls	r0, r3, #31
341894e6:	d50f      	bpl.n	34189508 <_printf_float+0x210>
341894e8:	9b05      	ldr	r3, [sp, #20]
341894ea:	465a      	mov	r2, fp
341894ec:	4631      	mov	r1, r6
341894ee:	4628      	mov	r0, r5
341894f0:	47b8      	blx	r7
341894f2:	3001      	adds	r0, #1
341894f4:	f43f af4a 	beq.w	3418938c <_printf_float+0x94>
341894f8:	f04f 0900 	mov.w	r9, #0
341894fc:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
34189500:	f104 0a1a 	add.w	sl, r4, #26
34189504:	45c8      	cmp	r8, r9
34189506:	dc09      	bgt.n	3418951c <_printf_float+0x224>
34189508:	6823      	ldr	r3, [r4, #0]
3418950a:	079b      	lsls	r3, r3, #30
3418950c:	f100 8109 	bmi.w	34189722 <_printf_float+0x42a>
34189510:	68e0      	ldr	r0, [r4, #12]
34189512:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34189514:	4298      	cmp	r0, r3
34189516:	bfb8      	it	lt
34189518:	4618      	movlt	r0, r3
3418951a:	e739      	b.n	34189390 <_printf_float+0x98>
3418951c:	2301      	movs	r3, #1
3418951e:	4652      	mov	r2, sl
34189520:	4631      	mov	r1, r6
34189522:	4628      	mov	r0, r5
34189524:	47b8      	blx	r7
34189526:	3001      	adds	r0, #1
34189528:	f43f af30 	beq.w	3418938c <_printf_float+0x94>
3418952c:	f109 0901 	add.w	r9, r9, #1
34189530:	e7e8      	b.n	34189504 <_printf_float+0x20c>
34189532:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189534:	2b00      	cmp	r3, #0
34189536:	dc3d      	bgt.n	341895b4 <_printf_float+0x2bc>
34189538:	2301      	movs	r3, #1
3418953a:	4a1d      	ldr	r2, [pc, #116]	@ (341895b0 <_printf_float+0x2b8>)
3418953c:	4631      	mov	r1, r6
3418953e:	4628      	mov	r0, r5
34189540:	47b8      	blx	r7
34189542:	3001      	adds	r0, #1
34189544:	f43f af22 	beq.w	3418938c <_printf_float+0x94>
34189548:	e9dd 3909 	ldrd	r3, r9, [sp, #36]	@ 0x24
3418954c:	ea59 0303 	orrs.w	r3, r9, r3
34189550:	d102      	bne.n	34189558 <_printf_float+0x260>
34189552:	6823      	ldr	r3, [r4, #0]
34189554:	07d9      	lsls	r1, r3, #31
34189556:	d5d7      	bpl.n	34189508 <_printf_float+0x210>
34189558:	9b05      	ldr	r3, [sp, #20]
3418955a:	465a      	mov	r2, fp
3418955c:	4631      	mov	r1, r6
3418955e:	4628      	mov	r0, r5
34189560:	47b8      	blx	r7
34189562:	3001      	adds	r0, #1
34189564:	f43f af12 	beq.w	3418938c <_printf_float+0x94>
34189568:	f04f 0a00 	mov.w	sl, #0
3418956c:	f104 0b1a 	add.w	fp, r4, #26
34189570:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189572:	425b      	negs	r3, r3
34189574:	4553      	cmp	r3, sl
34189576:	dc01      	bgt.n	3418957c <_printf_float+0x284>
34189578:	464b      	mov	r3, r9
3418957a:	e794      	b.n	341894a6 <_printf_float+0x1ae>
3418957c:	2301      	movs	r3, #1
3418957e:	465a      	mov	r2, fp
34189580:	4631      	mov	r1, r6
34189582:	4628      	mov	r0, r5
34189584:	47b8      	blx	r7
34189586:	3001      	adds	r0, #1
34189588:	f43f af00 	beq.w	3418938c <_printf_float+0x94>
3418958c:	f10a 0a01 	add.w	sl, sl, #1
34189590:	e7ee      	b.n	34189570 <_printf_float+0x278>
34189592:	bf00      	nop
34189594:	f3af 8000 	nop.w
34189598:	ffffffff 	.word	0xffffffff
3418959c:	7fefffff 	.word	0x7fefffff
341895a0:	3418bcb6 	.word	0x3418bcb6
341895a4:	3418bcb2 	.word	0x3418bcb2
341895a8:	3418bcbe 	.word	0x3418bcbe
341895ac:	3418bcba 	.word	0x3418bcba
341895b0:	3418bcc2 	.word	0x3418bcc2
341895b4:	6da3      	ldr	r3, [r4, #88]	@ 0x58
341895b6:	f8dd a028 	ldr.w	sl, [sp, #40]	@ 0x28
341895ba:	4553      	cmp	r3, sl
341895bc:	bfa8      	it	ge
341895be:	4653      	movge	r3, sl
341895c0:	2b00      	cmp	r3, #0
341895c2:	4699      	mov	r9, r3
341895c4:	dc37      	bgt.n	34189636 <_printf_float+0x33e>
341895c6:	2300      	movs	r3, #0
341895c8:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
341895cc:	f104 021a 	add.w	r2, r4, #26
341895d0:	9307      	str	r3, [sp, #28]
341895d2:	6da3      	ldr	r3, [r4, #88]	@ 0x58
341895d4:	9907      	ldr	r1, [sp, #28]
341895d6:	9306      	str	r3, [sp, #24]
341895d8:	eba3 0309 	sub.w	r3, r3, r9
341895dc:	428b      	cmp	r3, r1
341895de:	dc31      	bgt.n	34189644 <_printf_float+0x34c>
341895e0:	9b09      	ldr	r3, [sp, #36]	@ 0x24
341895e2:	459a      	cmp	sl, r3
341895e4:	dc3b      	bgt.n	3418965e <_printf_float+0x366>
341895e6:	6823      	ldr	r3, [r4, #0]
341895e8:	07da      	lsls	r2, r3, #31
341895ea:	d438      	bmi.n	3418965e <_printf_float+0x366>
341895ec:	9b09      	ldr	r3, [sp, #36]	@ 0x24
341895ee:	ebaa 0903 	sub.w	r9, sl, r3
341895f2:	9b06      	ldr	r3, [sp, #24]
341895f4:	ebaa 0303 	sub.w	r3, sl, r3
341895f8:	4599      	cmp	r9, r3
341895fa:	bfa8      	it	ge
341895fc:	4699      	movge	r9, r3
341895fe:	f1b9 0f00 	cmp.w	r9, #0
34189602:	dc34      	bgt.n	3418966e <_printf_float+0x376>
34189604:	f04f 0800 	mov.w	r8, #0
34189608:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
3418960c:	f104 0b1a 	add.w	fp, r4, #26
34189610:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189612:	ebaa 0303 	sub.w	r3, sl, r3
34189616:	eba3 0309 	sub.w	r3, r3, r9
3418961a:	4543      	cmp	r3, r8
3418961c:	f77f af74 	ble.w	34189508 <_printf_float+0x210>
34189620:	2301      	movs	r3, #1
34189622:	465a      	mov	r2, fp
34189624:	4631      	mov	r1, r6
34189626:	4628      	mov	r0, r5
34189628:	47b8      	blx	r7
3418962a:	3001      	adds	r0, #1
3418962c:	f43f aeae 	beq.w	3418938c <_printf_float+0x94>
34189630:	f108 0801 	add.w	r8, r8, #1
34189634:	e7ec      	b.n	34189610 <_printf_float+0x318>
34189636:	4642      	mov	r2, r8
34189638:	4631      	mov	r1, r6
3418963a:	4628      	mov	r0, r5
3418963c:	47b8      	blx	r7
3418963e:	3001      	adds	r0, #1
34189640:	d1c1      	bne.n	341895c6 <_printf_float+0x2ce>
34189642:	e6a3      	b.n	3418938c <_printf_float+0x94>
34189644:	2301      	movs	r3, #1
34189646:	4631      	mov	r1, r6
34189648:	4628      	mov	r0, r5
3418964a:	9206      	str	r2, [sp, #24]
3418964c:	47b8      	blx	r7
3418964e:	3001      	adds	r0, #1
34189650:	f43f ae9c 	beq.w	3418938c <_printf_float+0x94>
34189654:	9b07      	ldr	r3, [sp, #28]
34189656:	9a06      	ldr	r2, [sp, #24]
34189658:	3301      	adds	r3, #1
3418965a:	9307      	str	r3, [sp, #28]
3418965c:	e7b9      	b.n	341895d2 <_printf_float+0x2da>
3418965e:	9b05      	ldr	r3, [sp, #20]
34189660:	465a      	mov	r2, fp
34189662:	4631      	mov	r1, r6
34189664:	4628      	mov	r0, r5
34189666:	47b8      	blx	r7
34189668:	3001      	adds	r0, #1
3418966a:	d1bf      	bne.n	341895ec <_printf_float+0x2f4>
3418966c:	e68e      	b.n	3418938c <_printf_float+0x94>
3418966e:	9a06      	ldr	r2, [sp, #24]
34189670:	464b      	mov	r3, r9
34189672:	4631      	mov	r1, r6
34189674:	4628      	mov	r0, r5
34189676:	4442      	add	r2, r8
34189678:	47b8      	blx	r7
3418967a:	3001      	adds	r0, #1
3418967c:	d1c2      	bne.n	34189604 <_printf_float+0x30c>
3418967e:	e685      	b.n	3418938c <_printf_float+0x94>
34189680:	f8dd 9028 	ldr.w	r9, [sp, #40]	@ 0x28
34189684:	f1b9 0f01 	cmp.w	r9, #1
34189688:	dc01      	bgt.n	3418968e <_printf_float+0x396>
3418968a:	07db      	lsls	r3, r3, #31
3418968c:	d536      	bpl.n	341896fc <_printf_float+0x404>
3418968e:	2301      	movs	r3, #1
34189690:	4642      	mov	r2, r8
34189692:	4631      	mov	r1, r6
34189694:	4628      	mov	r0, r5
34189696:	47b8      	blx	r7
34189698:	3001      	adds	r0, #1
3418969a:	f43f ae77 	beq.w	3418938c <_printf_float+0x94>
3418969e:	9b05      	ldr	r3, [sp, #20]
341896a0:	465a      	mov	r2, fp
341896a2:	4631      	mov	r1, r6
341896a4:	4628      	mov	r0, r5
341896a6:	47b8      	blx	r7
341896a8:	3001      	adds	r0, #1
341896aa:	f43f ae6f 	beq.w	3418938c <_printf_float+0x94>
341896ae:	f109 39ff 	add.w	r9, r9, #4294967295	@ 0xffffffff
341896b2:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
341896b6:	eeb5 7b40 	vcmp.f64	d7, #0.0
341896ba:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341896be:	d018      	beq.n	341896f2 <_printf_float+0x3fa>
341896c0:	464b      	mov	r3, r9
341896c2:	f108 0201 	add.w	r2, r8, #1
341896c6:	4631      	mov	r1, r6
341896c8:	4628      	mov	r0, r5
341896ca:	47b8      	blx	r7
341896cc:	3001      	adds	r0, #1
341896ce:	d10c      	bne.n	341896ea <_printf_float+0x3f2>
341896d0:	e65c      	b.n	3418938c <_printf_float+0x94>
341896d2:	2301      	movs	r3, #1
341896d4:	465a      	mov	r2, fp
341896d6:	4631      	mov	r1, r6
341896d8:	4628      	mov	r0, r5
341896da:	47b8      	blx	r7
341896dc:	3001      	adds	r0, #1
341896de:	f43f ae55 	beq.w	3418938c <_printf_float+0x94>
341896e2:	f108 0801 	add.w	r8, r8, #1
341896e6:	45c8      	cmp	r8, r9
341896e8:	dbf3      	blt.n	341896d2 <_printf_float+0x3da>
341896ea:	4653      	mov	r3, sl
341896ec:	f104 0250 	add.w	r2, r4, #80	@ 0x50
341896f0:	e6da      	b.n	341894a8 <_printf_float+0x1b0>
341896f2:	f04f 0800 	mov.w	r8, #0
341896f6:	f104 0b1a 	add.w	fp, r4, #26
341896fa:	e7f4      	b.n	341896e6 <_printf_float+0x3ee>
341896fc:	2301      	movs	r3, #1
341896fe:	4642      	mov	r2, r8
34189700:	e7e1      	b.n	341896c6 <_printf_float+0x3ce>
34189702:	2301      	movs	r3, #1
34189704:	464a      	mov	r2, r9
34189706:	4631      	mov	r1, r6
34189708:	4628      	mov	r0, r5
3418970a:	47b8      	blx	r7
3418970c:	3001      	adds	r0, #1
3418970e:	f43f ae3d 	beq.w	3418938c <_printf_float+0x94>
34189712:	f108 0801 	add.w	r8, r8, #1
34189716:	68e3      	ldr	r3, [r4, #12]
34189718:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418971a:	1a5b      	subs	r3, r3, r1
3418971c:	4543      	cmp	r3, r8
3418971e:	dcf0      	bgt.n	34189702 <_printf_float+0x40a>
34189720:	e6f6      	b.n	34189510 <_printf_float+0x218>
34189722:	f04f 0800 	mov.w	r8, #0
34189726:	f104 0919 	add.w	r9, r4, #25
3418972a:	e7f4      	b.n	34189716 <_printf_float+0x41e>

3418972c <_printf_common>:
3418972c:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
34189730:	4616      	mov	r6, r2
34189732:	4698      	mov	r8, r3
34189734:	688a      	ldr	r2, [r1, #8]
34189736:	4607      	mov	r7, r0
34189738:	690b      	ldr	r3, [r1, #16]
3418973a:	460c      	mov	r4, r1
3418973c:	f8dd 9020 	ldr.w	r9, [sp, #32]
34189740:	4293      	cmp	r3, r2
34189742:	bfb8      	it	lt
34189744:	4613      	movlt	r3, r2
34189746:	6033      	str	r3, [r6, #0]
34189748:	f891 2043 	ldrb.w	r2, [r1, #67]	@ 0x43
3418974c:	b10a      	cbz	r2, 34189752 <_printf_common+0x26>
3418974e:	3301      	adds	r3, #1
34189750:	6033      	str	r3, [r6, #0]
34189752:	6823      	ldr	r3, [r4, #0]
34189754:	0699      	lsls	r1, r3, #26
34189756:	bf42      	ittt	mi
34189758:	6833      	ldrmi	r3, [r6, #0]
3418975a:	3302      	addmi	r3, #2
3418975c:	6033      	strmi	r3, [r6, #0]
3418975e:	6825      	ldr	r5, [r4, #0]
34189760:	f015 0506 	ands.w	r5, r5, #6
34189764:	d106      	bne.n	34189774 <_printf_common+0x48>
34189766:	f104 0a19 	add.w	sl, r4, #25
3418976a:	68e3      	ldr	r3, [r4, #12]
3418976c:	6832      	ldr	r2, [r6, #0]
3418976e:	1a9b      	subs	r3, r3, r2
34189770:	42ab      	cmp	r3, r5
34189772:	dc2b      	bgt.n	341897cc <_printf_common+0xa0>
34189774:	f894 3043 	ldrb.w	r3, [r4, #67]	@ 0x43
34189778:	6822      	ldr	r2, [r4, #0]
3418977a:	3b00      	subs	r3, #0
3418977c:	bf18      	it	ne
3418977e:	2301      	movne	r3, #1
34189780:	0692      	lsls	r2, r2, #26
34189782:	d430      	bmi.n	341897e6 <_printf_common+0xba>
34189784:	f104 0243 	add.w	r2, r4, #67	@ 0x43
34189788:	4641      	mov	r1, r8
3418978a:	4638      	mov	r0, r7
3418978c:	47c8      	blx	r9
3418978e:	3001      	adds	r0, #1
34189790:	d023      	beq.n	341897da <_printf_common+0xae>
34189792:	6823      	ldr	r3, [r4, #0]
34189794:	341a      	adds	r4, #26
34189796:	f854 2c0a 	ldr.w	r2, [r4, #-10]
3418979a:	f003 0306 	and.w	r3, r3, #6
3418979e:	2b04      	cmp	r3, #4
341897a0:	bf0a      	itet	eq
341897a2:	f854 5c0e 	ldreq.w	r5, [r4, #-14]
341897a6:	2500      	movne	r5, #0
341897a8:	6833      	ldreq	r3, [r6, #0]
341897aa:	f04f 0600 	mov.w	r6, #0
341897ae:	bf08      	it	eq
341897b0:	1aed      	subeq	r5, r5, r3
341897b2:	f854 3c12 	ldr.w	r3, [r4, #-18]
341897b6:	bf08      	it	eq
341897b8:	ea25 75e5 	biceq.w	r5, r5, r5, asr #31
341897bc:	4293      	cmp	r3, r2
341897be:	bfc4      	itt	gt
341897c0:	1a9b      	subgt	r3, r3, r2
341897c2:	18ed      	addgt	r5, r5, r3
341897c4:	42b5      	cmp	r5, r6
341897c6:	d11a      	bne.n	341897fe <_printf_common+0xd2>
341897c8:	2000      	movs	r0, #0
341897ca:	e008      	b.n	341897de <_printf_common+0xb2>
341897cc:	2301      	movs	r3, #1
341897ce:	4652      	mov	r2, sl
341897d0:	4641      	mov	r1, r8
341897d2:	4638      	mov	r0, r7
341897d4:	47c8      	blx	r9
341897d6:	3001      	adds	r0, #1
341897d8:	d103      	bne.n	341897e2 <_printf_common+0xb6>
341897da:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341897de:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
341897e2:	3501      	adds	r5, #1
341897e4:	e7c1      	b.n	3418976a <_printf_common+0x3e>
341897e6:	18e1      	adds	r1, r4, r3
341897e8:	1c5a      	adds	r2, r3, #1
341897ea:	2030      	movs	r0, #48	@ 0x30
341897ec:	3302      	adds	r3, #2
341897ee:	4422      	add	r2, r4
341897f0:	f881 0043 	strb.w	r0, [r1, #67]	@ 0x43
341897f4:	f894 1045 	ldrb.w	r1, [r4, #69]	@ 0x45
341897f8:	f882 1043 	strb.w	r1, [r2, #67]	@ 0x43
341897fc:	e7c2      	b.n	34189784 <_printf_common+0x58>
341897fe:	2301      	movs	r3, #1
34189800:	4622      	mov	r2, r4
34189802:	4641      	mov	r1, r8
34189804:	4638      	mov	r0, r7
34189806:	47c8      	blx	r9
34189808:	3001      	adds	r0, #1
3418980a:	d0e6      	beq.n	341897da <_printf_common+0xae>
3418980c:	3601      	adds	r6, #1
3418980e:	e7d9      	b.n	341897c4 <_printf_common+0x98>

34189810 <_printf_i>:
34189810:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
34189814:	7e0d      	ldrb	r5, [r1, #24]
34189816:	b085      	sub	sp, #20
34189818:	4690      	mov	r8, r2
3418981a:	4607      	mov	r7, r0
3418981c:	2d78      	cmp	r5, #120	@ 0x78
3418981e:	460c      	mov	r4, r1
34189820:	4699      	mov	r9, r3
34189822:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
34189824:	f101 0243 	add.w	r2, r1, #67	@ 0x43
34189828:	d807      	bhi.n	3418983a <_printf_i+0x2a>
3418982a:	2d62      	cmp	r5, #98	@ 0x62
3418982c:	d80a      	bhi.n	34189844 <_printf_i+0x34>
3418982e:	2d00      	cmp	r5, #0
34189830:	f000 80d7 	beq.w	341899e2 <_printf_i+0x1d2>
34189834:	2d58      	cmp	r5, #88	@ 0x58
34189836:	f000 80bc 	beq.w	341899b2 <_printf_i+0x1a2>
3418983a:	f104 0642 	add.w	r6, r4, #66	@ 0x42
3418983e:	f884 5042 	strb.w	r5, [r4, #66]	@ 0x42
34189842:	e03b      	b.n	341898bc <_printf_i+0xac>
34189844:	f1a5 0363 	sub.w	r3, r5, #99	@ 0x63
34189848:	2b15      	cmp	r3, #21
3418984a:	d8f6      	bhi.n	3418983a <_printf_i+0x2a>
3418984c:	a101      	add	r1, pc, #4	@ (adr r1, 34189854 <_printf_i+0x44>)
3418984e:	f851 f023 	ldr.w	pc, [r1, r3, lsl #2]
34189852:	bf00      	nop
34189854:	341898ad 	.word	0x341898ad
34189858:	341898c1 	.word	0x341898c1
3418985c:	3418983b 	.word	0x3418983b
34189860:	3418983b 	.word	0x3418983b
34189864:	3418983b 	.word	0x3418983b
34189868:	3418983b 	.word	0x3418983b
3418986c:	341898c1 	.word	0x341898c1
34189870:	3418983b 	.word	0x3418983b
34189874:	3418983b 	.word	0x3418983b
34189878:	3418983b 	.word	0x3418983b
3418987c:	3418983b 	.word	0x3418983b
34189880:	341899c9 	.word	0x341899c9
34189884:	341898eb 	.word	0x341898eb
34189888:	3418997b 	.word	0x3418997b
3418988c:	3418983b 	.word	0x3418983b
34189890:	3418983b 	.word	0x3418983b
34189894:	341899eb 	.word	0x341899eb
34189898:	3418983b 	.word	0x3418983b
3418989c:	341898eb 	.word	0x341898eb
341898a0:	3418983b 	.word	0x3418983b
341898a4:	3418983b 	.word	0x3418983b
341898a8:	34189983 	.word	0x34189983
341898ac:	6833      	ldr	r3, [r6, #0]
341898ae:	1d1a      	adds	r2, r3, #4
341898b0:	681b      	ldr	r3, [r3, #0]
341898b2:	6032      	str	r2, [r6, #0]
341898b4:	f104 0642 	add.w	r6, r4, #66	@ 0x42
341898b8:	f884 3042 	strb.w	r3, [r4, #66]	@ 0x42
341898bc:	2301      	movs	r3, #1
341898be:	e0a1      	b.n	34189a04 <_printf_i+0x1f4>
341898c0:	6833      	ldr	r3, [r6, #0]
341898c2:	6820      	ldr	r0, [r4, #0]
341898c4:	1d19      	adds	r1, r3, #4
341898c6:	6031      	str	r1, [r6, #0]
341898c8:	0606      	lsls	r6, r0, #24
341898ca:	d501      	bpl.n	341898d0 <_printf_i+0xc0>
341898cc:	681d      	ldr	r5, [r3, #0]
341898ce:	e003      	b.n	341898d8 <_printf_i+0xc8>
341898d0:	0645      	lsls	r5, r0, #25
341898d2:	d5fb      	bpl.n	341898cc <_printf_i+0xbc>
341898d4:	f9b3 5000 	ldrsh.w	r5, [r3]
341898d8:	2d00      	cmp	r5, #0
341898da:	da03      	bge.n	341898e4 <_printf_i+0xd4>
341898dc:	232d      	movs	r3, #45	@ 0x2d
341898de:	426d      	negs	r5, r5
341898e0:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
341898e4:	485b      	ldr	r0, [pc, #364]	@ (34189a54 <_printf_i+0x244>)
341898e6:	230a      	movs	r3, #10
341898e8:	e011      	b.n	3418990e <_printf_i+0xfe>
341898ea:	6821      	ldr	r1, [r4, #0]
341898ec:	6833      	ldr	r3, [r6, #0]
341898ee:	0608      	lsls	r0, r1, #24
341898f0:	f853 5b04 	ldr.w	r5, [r3], #4
341898f4:	d402      	bmi.n	341898fc <_printf_i+0xec>
341898f6:	0649      	lsls	r1, r1, #25
341898f8:	bf48      	it	mi
341898fa:	b2ad      	uxthmi	r5, r5
341898fc:	6033      	str	r3, [r6, #0]
341898fe:	7e23      	ldrb	r3, [r4, #24]
34189900:	4854      	ldr	r0, [pc, #336]	@ (34189a54 <_printf_i+0x244>)
34189902:	2b6f      	cmp	r3, #111	@ 0x6f
34189904:	d15c      	bne.n	341899c0 <_printf_i+0x1b0>
34189906:	2308      	movs	r3, #8
34189908:	2100      	movs	r1, #0
3418990a:	f884 1043 	strb.w	r1, [r4, #67]	@ 0x43
3418990e:	6866      	ldr	r6, [r4, #4]
34189910:	2e00      	cmp	r6, #0
34189912:	60a6      	str	r6, [r4, #8]
34189914:	db05      	blt.n	34189922 <_printf_i+0x112>
34189916:	6821      	ldr	r1, [r4, #0]
34189918:	432e      	orrs	r6, r5
3418991a:	f021 0104 	bic.w	r1, r1, #4
3418991e:	6021      	str	r1, [r4, #0]
34189920:	d050      	beq.n	341899c4 <_printf_i+0x1b4>
34189922:	4616      	mov	r6, r2
34189924:	fbb5 f1f3 	udiv	r1, r5, r3
34189928:	fb03 5c11 	mls	ip, r3, r1, r5
3418992c:	f810 c00c 	ldrb.w	ip, [r0, ip]
34189930:	f806 cd01 	strb.w	ip, [r6, #-1]!
34189934:	46ac      	mov	ip, r5
34189936:	460d      	mov	r5, r1
34189938:	4563      	cmp	r3, ip
3418993a:	d9f3      	bls.n	34189924 <_printf_i+0x114>
3418993c:	2b08      	cmp	r3, #8
3418993e:	d10b      	bne.n	34189958 <_printf_i+0x148>
34189940:	6823      	ldr	r3, [r4, #0]
34189942:	07db      	lsls	r3, r3, #31
34189944:	d508      	bpl.n	34189958 <_printf_i+0x148>
34189946:	6923      	ldr	r3, [r4, #16]
34189948:	6861      	ldr	r1, [r4, #4]
3418994a:	4299      	cmp	r1, r3
3418994c:	bfde      	ittt	le
3418994e:	2330      	movle	r3, #48	@ 0x30
34189950:	f806 3c01 	strble.w	r3, [r6, #-1]
34189954:	f106 36ff 	addle.w	r6, r6, #4294967295	@ 0xffffffff
34189958:	1b92      	subs	r2, r2, r6
3418995a:	6122      	str	r2, [r4, #16]
3418995c:	4643      	mov	r3, r8
3418995e:	aa03      	add	r2, sp, #12
34189960:	4621      	mov	r1, r4
34189962:	4638      	mov	r0, r7
34189964:	f8cd 9000 	str.w	r9, [sp]
34189968:	f7ff fee0 	bl	3418972c <_printf_common>
3418996c:	3001      	adds	r0, #1
3418996e:	d14e      	bne.n	34189a0e <_printf_i+0x1fe>
34189970:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189974:	b005      	add	sp, #20
34189976:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418997a:	6823      	ldr	r3, [r4, #0]
3418997c:	f043 0320 	orr.w	r3, r3, #32
34189980:	6023      	str	r3, [r4, #0]
34189982:	2578      	movs	r5, #120	@ 0x78
34189984:	4834      	ldr	r0, [pc, #208]	@ (34189a58 <_printf_i+0x248>)
34189986:	6823      	ldr	r3, [r4, #0]
34189988:	f884 5045 	strb.w	r5, [r4, #69]	@ 0x45
3418998c:	f013 0f80 	tst.w	r3, #128	@ 0x80
34189990:	6831      	ldr	r1, [r6, #0]
34189992:	f851 5b04 	ldr.w	r5, [r1], #4
34189996:	d103      	bne.n	341899a0 <_printf_i+0x190>
34189998:	f013 0f40 	tst.w	r3, #64	@ 0x40
3418999c:	bf18      	it	ne
3418999e:	b2ad      	uxthne	r5, r5
341899a0:	6031      	str	r1, [r6, #0]
341899a2:	07d9      	lsls	r1, r3, #31
341899a4:	bf44      	itt	mi
341899a6:	f043 0320 	orrmi.w	r3, r3, #32
341899aa:	6023      	strmi	r3, [r4, #0]
341899ac:	b11d      	cbz	r5, 341899b6 <_printf_i+0x1a6>
341899ae:	2310      	movs	r3, #16
341899b0:	e7aa      	b.n	34189908 <_printf_i+0xf8>
341899b2:	4828      	ldr	r0, [pc, #160]	@ (34189a54 <_printf_i+0x244>)
341899b4:	e7e7      	b.n	34189986 <_printf_i+0x176>
341899b6:	6823      	ldr	r3, [r4, #0]
341899b8:	f023 0320 	bic.w	r3, r3, #32
341899bc:	6023      	str	r3, [r4, #0]
341899be:	e7f6      	b.n	341899ae <_printf_i+0x19e>
341899c0:	230a      	movs	r3, #10
341899c2:	e7a1      	b.n	34189908 <_printf_i+0xf8>
341899c4:	4616      	mov	r6, r2
341899c6:	e7b9      	b.n	3418993c <_printf_i+0x12c>
341899c8:	6833      	ldr	r3, [r6, #0]
341899ca:	6825      	ldr	r5, [r4, #0]
341899cc:	1d18      	adds	r0, r3, #4
341899ce:	6961      	ldr	r1, [r4, #20]
341899d0:	6030      	str	r0, [r6, #0]
341899d2:	062e      	lsls	r6, r5, #24
341899d4:	681b      	ldr	r3, [r3, #0]
341899d6:	d501      	bpl.n	341899dc <_printf_i+0x1cc>
341899d8:	6019      	str	r1, [r3, #0]
341899da:	e002      	b.n	341899e2 <_printf_i+0x1d2>
341899dc:	0668      	lsls	r0, r5, #25
341899de:	d5fb      	bpl.n	341899d8 <_printf_i+0x1c8>
341899e0:	8019      	strh	r1, [r3, #0]
341899e2:	2300      	movs	r3, #0
341899e4:	4616      	mov	r6, r2
341899e6:	6123      	str	r3, [r4, #16]
341899e8:	e7b8      	b.n	3418995c <_printf_i+0x14c>
341899ea:	6833      	ldr	r3, [r6, #0]
341899ec:	2100      	movs	r1, #0
341899ee:	1d1a      	adds	r2, r3, #4
341899f0:	6032      	str	r2, [r6, #0]
341899f2:	681e      	ldr	r6, [r3, #0]
341899f4:	6862      	ldr	r2, [r4, #4]
341899f6:	4630      	mov	r0, r6
341899f8:	f000 fab9 	bl	34189f6e <memchr>
341899fc:	b108      	cbz	r0, 34189a02 <_printf_i+0x1f2>
341899fe:	1b80      	subs	r0, r0, r6
34189a00:	6060      	str	r0, [r4, #4]
34189a02:	6863      	ldr	r3, [r4, #4]
34189a04:	6123      	str	r3, [r4, #16]
34189a06:	2300      	movs	r3, #0
34189a08:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189a0c:	e7a6      	b.n	3418995c <_printf_i+0x14c>
34189a0e:	6923      	ldr	r3, [r4, #16]
34189a10:	4632      	mov	r2, r6
34189a12:	4641      	mov	r1, r8
34189a14:	4638      	mov	r0, r7
34189a16:	47c8      	blx	r9
34189a18:	3001      	adds	r0, #1
34189a1a:	d0a9      	beq.n	34189970 <_printf_i+0x160>
34189a1c:	6823      	ldr	r3, [r4, #0]
34189a1e:	079b      	lsls	r3, r3, #30
34189a20:	d413      	bmi.n	34189a4a <_printf_i+0x23a>
34189a22:	68e0      	ldr	r0, [r4, #12]
34189a24:	9b03      	ldr	r3, [sp, #12]
34189a26:	4298      	cmp	r0, r3
34189a28:	bfb8      	it	lt
34189a2a:	4618      	movlt	r0, r3
34189a2c:	e7a2      	b.n	34189974 <_printf_i+0x164>
34189a2e:	2301      	movs	r3, #1
34189a30:	4632      	mov	r2, r6
34189a32:	4641      	mov	r1, r8
34189a34:	4638      	mov	r0, r7
34189a36:	47c8      	blx	r9
34189a38:	3001      	adds	r0, #1
34189a3a:	d099      	beq.n	34189970 <_printf_i+0x160>
34189a3c:	3501      	adds	r5, #1
34189a3e:	68e3      	ldr	r3, [r4, #12]
34189a40:	9903      	ldr	r1, [sp, #12]
34189a42:	1a5b      	subs	r3, r3, r1
34189a44:	42ab      	cmp	r3, r5
34189a46:	dcf2      	bgt.n	34189a2e <_printf_i+0x21e>
34189a48:	e7eb      	b.n	34189a22 <_printf_i+0x212>
34189a4a:	2500      	movs	r5, #0
34189a4c:	f104 0619 	add.w	r6, r4, #25
34189a50:	e7f5      	b.n	34189a3e <_printf_i+0x22e>
34189a52:	bf00      	nop
34189a54:	3418bcc4 	.word	0x3418bcc4
34189a58:	3418bcd5 	.word	0x3418bcd5

34189a5c <std>:
34189a5c:	2300      	movs	r3, #0
34189a5e:	b510      	push	{r4, lr}
34189a60:	4604      	mov	r4, r0
34189a62:	6083      	str	r3, [r0, #8]
34189a64:	8181      	strh	r1, [r0, #12]
34189a66:	4619      	mov	r1, r3
34189a68:	6643      	str	r3, [r0, #100]	@ 0x64
34189a6a:	81c2      	strh	r2, [r0, #14]
34189a6c:	2208      	movs	r2, #8
34189a6e:	6183      	str	r3, [r0, #24]
34189a70:	e9c0 3300 	strd	r3, r3, [r0]
34189a74:	e9c0 3304 	strd	r3, r3, [r0, #16]
34189a78:	305c      	adds	r0, #92	@ 0x5c
34189a7a:	f000 f9f9 	bl	34189e70 <memset>
34189a7e:	4b0d      	ldr	r3, [pc, #52]	@ (34189ab4 <std+0x58>)
34189a80:	6224      	str	r4, [r4, #32]
34189a82:	6263      	str	r3, [r4, #36]	@ 0x24
34189a84:	4b0c      	ldr	r3, [pc, #48]	@ (34189ab8 <std+0x5c>)
34189a86:	62a3      	str	r3, [r4, #40]	@ 0x28
34189a88:	4b0c      	ldr	r3, [pc, #48]	@ (34189abc <std+0x60>)
34189a8a:	62e3      	str	r3, [r4, #44]	@ 0x2c
34189a8c:	4b0c      	ldr	r3, [pc, #48]	@ (34189ac0 <std+0x64>)
34189a8e:	6323      	str	r3, [r4, #48]	@ 0x30
34189a90:	4b0c      	ldr	r3, [pc, #48]	@ (34189ac4 <std+0x68>)
34189a92:	429c      	cmp	r4, r3
34189a94:	d006      	beq.n	34189aa4 <std+0x48>
34189a96:	f103 0268 	add.w	r2, r3, #104	@ 0x68
34189a9a:	4294      	cmp	r4, r2
34189a9c:	d002      	beq.n	34189aa4 <std+0x48>
34189a9e:	33d0      	adds	r3, #208	@ 0xd0
34189aa0:	429c      	cmp	r4, r3
34189aa2:	d105      	bne.n	34189ab0 <std+0x54>
34189aa4:	f104 0058 	add.w	r0, r4, #88	@ 0x58
34189aa8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189aac:	f000 ba5c 	b.w	34189f68 <__retarget_lock_init_recursive>
34189ab0:	bd10      	pop	{r4, pc}
34189ab2:	bf00      	nop
34189ab4:	34189cc5 	.word	0x34189cc5
34189ab8:	34189ce7 	.word	0x34189ce7
34189abc:	34189d1f 	.word	0x34189d1f
34189ac0:	34189d45 	.word	0x34189d45
34189ac4:	341d41b4 	.word	0x341d41b4

34189ac8 <stdio_exit_handler>:
34189ac8:	4a02      	ldr	r2, [pc, #8]	@ (34189ad4 <stdio_exit_handler+0xc>)
34189aca:	4903      	ldr	r1, [pc, #12]	@ (34189ad8 <stdio_exit_handler+0x10>)
34189acc:	4803      	ldr	r0, [pc, #12]	@ (34189adc <stdio_exit_handler+0x14>)
34189ace:	f000 b86b 	b.w	34189ba8 <_fwalk_sglue>
34189ad2:	bf00      	nop
34189ad4:	341c780c 	.word	0x341c780c
34189ad8:	3418b7e9 	.word	0x3418b7e9
34189adc:	341c781c 	.word	0x341c781c

34189ae0 <cleanup_stdio>:
34189ae0:	6841      	ldr	r1, [r0, #4]
34189ae2:	4b0c      	ldr	r3, [pc, #48]	@ (34189b14 <cleanup_stdio+0x34>)
34189ae4:	4299      	cmp	r1, r3
34189ae6:	b510      	push	{r4, lr}
34189ae8:	4604      	mov	r4, r0
34189aea:	d001      	beq.n	34189af0 <cleanup_stdio+0x10>
34189aec:	f001 fe7c 	bl	3418b7e8 <_fflush_r>
34189af0:	68a1      	ldr	r1, [r4, #8]
34189af2:	4b09      	ldr	r3, [pc, #36]	@ (34189b18 <cleanup_stdio+0x38>)
34189af4:	4299      	cmp	r1, r3
34189af6:	d002      	beq.n	34189afe <cleanup_stdio+0x1e>
34189af8:	4620      	mov	r0, r4
34189afa:	f001 fe75 	bl	3418b7e8 <_fflush_r>
34189afe:	68e1      	ldr	r1, [r4, #12]
34189b00:	4b06      	ldr	r3, [pc, #24]	@ (34189b1c <cleanup_stdio+0x3c>)
34189b02:	4299      	cmp	r1, r3
34189b04:	d004      	beq.n	34189b10 <cleanup_stdio+0x30>
34189b06:	4620      	mov	r0, r4
34189b08:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189b0c:	f001 be6c 	b.w	3418b7e8 <_fflush_r>
34189b10:	bd10      	pop	{r4, pc}
34189b12:	bf00      	nop
34189b14:	341d41b4 	.word	0x341d41b4
34189b18:	341d421c 	.word	0x341d421c
34189b1c:	341d4284 	.word	0x341d4284

34189b20 <global_stdio_init.part.0>:
34189b20:	4b0c      	ldr	r3, [pc, #48]	@ (34189b54 <global_stdio_init.part.0+0x34>)
34189b22:	2104      	movs	r1, #4
34189b24:	4a0c      	ldr	r2, [pc, #48]	@ (34189b58 <global_stdio_init.part.0+0x38>)
34189b26:	480d      	ldr	r0, [pc, #52]	@ (34189b5c <global_stdio_init.part.0+0x3c>)
34189b28:	b510      	push	{r4, lr}
34189b2a:	601a      	str	r2, [r3, #0]
34189b2c:	2200      	movs	r2, #0
34189b2e:	f7ff ff95 	bl	34189a5c <std>
34189b32:	4b0a      	ldr	r3, [pc, #40]	@ (34189b5c <global_stdio_init.part.0+0x3c>)
34189b34:	2201      	movs	r2, #1
34189b36:	2109      	movs	r1, #9
34189b38:	461c      	mov	r4, r3
34189b3a:	f103 0068 	add.w	r0, r3, #104	@ 0x68
34189b3e:	f7ff ff8d 	bl	34189a5c <std>
34189b42:	2202      	movs	r2, #2
34189b44:	f104 00d0 	add.w	r0, r4, #208	@ 0xd0
34189b48:	2112      	movs	r1, #18
34189b4a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189b4e:	f7ff bf85 	b.w	34189a5c <std>
34189b52:	bf00      	nop
34189b54:	341d42ec 	.word	0x341d42ec
34189b58:	34189ac9 	.word	0x34189ac9
34189b5c:	341d41b4 	.word	0x341d41b4

34189b60 <__sfp_lock_acquire>:
34189b60:	4801      	ldr	r0, [pc, #4]	@ (34189b68 <__sfp_lock_acquire+0x8>)
34189b62:	f000 ba02 	b.w	34189f6a <__retarget_lock_acquire_recursive>
34189b66:	bf00      	nop
34189b68:	341d42f5 	.word	0x341d42f5

34189b6c <__sfp_lock_release>:
34189b6c:	4801      	ldr	r0, [pc, #4]	@ (34189b74 <__sfp_lock_release+0x8>)
34189b6e:	f000 b9fd 	b.w	34189f6c <__retarget_lock_release_recursive>
34189b72:	bf00      	nop
34189b74:	341d42f5 	.word	0x341d42f5

34189b78 <__sinit>:
34189b78:	b510      	push	{r4, lr}
34189b7a:	4604      	mov	r4, r0
34189b7c:	f7ff fff0 	bl	34189b60 <__sfp_lock_acquire>
34189b80:	6a23      	ldr	r3, [r4, #32]
34189b82:	b11b      	cbz	r3, 34189b8c <__sinit+0x14>
34189b84:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189b88:	f7ff bff0 	b.w	34189b6c <__sfp_lock_release>
34189b8c:	4b04      	ldr	r3, [pc, #16]	@ (34189ba0 <__sinit+0x28>)
34189b8e:	6223      	str	r3, [r4, #32]
34189b90:	4b04      	ldr	r3, [pc, #16]	@ (34189ba4 <__sinit+0x2c>)
34189b92:	681b      	ldr	r3, [r3, #0]
34189b94:	2b00      	cmp	r3, #0
34189b96:	d1f5      	bne.n	34189b84 <__sinit+0xc>
34189b98:	f7ff ffc2 	bl	34189b20 <global_stdio_init.part.0>
34189b9c:	e7f2      	b.n	34189b84 <__sinit+0xc>
34189b9e:	bf00      	nop
34189ba0:	34189ae1 	.word	0x34189ae1
34189ba4:	341d42ec 	.word	0x341d42ec

34189ba8 <_fwalk_sglue>:
34189ba8:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34189bac:	4607      	mov	r7, r0
34189bae:	4688      	mov	r8, r1
34189bb0:	4614      	mov	r4, r2
34189bb2:	2600      	movs	r6, #0
34189bb4:	e9d4 9501 	ldrd	r9, r5, [r4, #4]
34189bb8:	f1b9 0901 	subs.w	r9, r9, #1
34189bbc:	d505      	bpl.n	34189bca <_fwalk_sglue+0x22>
34189bbe:	6824      	ldr	r4, [r4, #0]
34189bc0:	2c00      	cmp	r4, #0
34189bc2:	d1f7      	bne.n	34189bb4 <_fwalk_sglue+0xc>
34189bc4:	4630      	mov	r0, r6
34189bc6:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34189bca:	89ab      	ldrh	r3, [r5, #12]
34189bcc:	2b01      	cmp	r3, #1
34189bce:	d907      	bls.n	34189be0 <_fwalk_sglue+0x38>
34189bd0:	f9b5 300e 	ldrsh.w	r3, [r5, #14]
34189bd4:	3301      	adds	r3, #1
34189bd6:	d003      	beq.n	34189be0 <_fwalk_sglue+0x38>
34189bd8:	4629      	mov	r1, r5
34189bda:	4638      	mov	r0, r7
34189bdc:	47c0      	blx	r8
34189bde:	4306      	orrs	r6, r0
34189be0:	3568      	adds	r5, #104	@ 0x68
34189be2:	e7e9      	b.n	34189bb8 <_fwalk_sglue+0x10>

34189be4 <iprintf>:
34189be4:	b40f      	push	{r0, r1, r2, r3}
34189be6:	b507      	push	{r0, r1, r2, lr}
34189be8:	4906      	ldr	r1, [pc, #24]	@ (34189c04 <iprintf+0x20>)
34189bea:	ab04      	add	r3, sp, #16
34189bec:	6808      	ldr	r0, [r1, #0]
34189bee:	f853 2b04 	ldr.w	r2, [r3], #4
34189bf2:	6881      	ldr	r1, [r0, #8]
34189bf4:	9301      	str	r3, [sp, #4]
34189bf6:	f001 fc63 	bl	3418b4c0 <_vfiprintf_r>
34189bfa:	b003      	add	sp, #12
34189bfc:	f85d eb04 	ldr.w	lr, [sp], #4
34189c00:	b004      	add	sp, #16
34189c02:	4770      	bx	lr
34189c04:	341c7818 	.word	0x341c7818

34189c08 <_puts_r>:
34189c08:	6a03      	ldr	r3, [r0, #32]
34189c0a:	b570      	push	{r4, r5, r6, lr}
34189c0c:	4605      	mov	r5, r0
34189c0e:	460e      	mov	r6, r1
34189c10:	6884      	ldr	r4, [r0, #8]
34189c12:	b90b      	cbnz	r3, 34189c18 <_puts_r+0x10>
34189c14:	f7ff ffb0 	bl	34189b78 <__sinit>
34189c18:	6e63      	ldr	r3, [r4, #100]	@ 0x64
34189c1a:	07db      	lsls	r3, r3, #31
34189c1c:	d405      	bmi.n	34189c2a <_puts_r+0x22>
34189c1e:	89a3      	ldrh	r3, [r4, #12]
34189c20:	0598      	lsls	r0, r3, #22
34189c22:	d402      	bmi.n	34189c2a <_puts_r+0x22>
34189c24:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34189c26:	f000 f9a0 	bl	34189f6a <__retarget_lock_acquire_recursive>
34189c2a:	89a3      	ldrh	r3, [r4, #12]
34189c2c:	0719      	lsls	r1, r3, #28
34189c2e:	d502      	bpl.n	34189c36 <_puts_r+0x2e>
34189c30:	6923      	ldr	r3, [r4, #16]
34189c32:	2b00      	cmp	r3, #0
34189c34:	d135      	bne.n	34189ca2 <_puts_r+0x9a>
34189c36:	4621      	mov	r1, r4
34189c38:	4628      	mov	r0, r5
34189c3a:	f000 f8c5 	bl	34189dc8 <__swsetup_r>
34189c3e:	b380      	cbz	r0, 34189ca2 <_puts_r+0x9a>
34189c40:	f04f 35ff 	mov.w	r5, #4294967295	@ 0xffffffff
34189c44:	6e63      	ldr	r3, [r4, #100]	@ 0x64
34189c46:	07da      	lsls	r2, r3, #31
34189c48:	d405      	bmi.n	34189c56 <_puts_r+0x4e>
34189c4a:	89a3      	ldrh	r3, [r4, #12]
34189c4c:	059b      	lsls	r3, r3, #22
34189c4e:	d402      	bmi.n	34189c56 <_puts_r+0x4e>
34189c50:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34189c52:	f000 f98b 	bl	34189f6c <__retarget_lock_release_recursive>
34189c56:	4628      	mov	r0, r5
34189c58:	bd70      	pop	{r4, r5, r6, pc}
34189c5a:	2b00      	cmp	r3, #0
34189c5c:	da04      	bge.n	34189c68 <_puts_r+0x60>
34189c5e:	69a2      	ldr	r2, [r4, #24]
34189c60:	4293      	cmp	r3, r2
34189c62:	db17      	blt.n	34189c94 <_puts_r+0x8c>
34189c64:	290a      	cmp	r1, #10
34189c66:	d015      	beq.n	34189c94 <_puts_r+0x8c>
34189c68:	6823      	ldr	r3, [r4, #0]
34189c6a:	1c5a      	adds	r2, r3, #1
34189c6c:	6022      	str	r2, [r4, #0]
34189c6e:	7019      	strb	r1, [r3, #0]
34189c70:	68a3      	ldr	r3, [r4, #8]
34189c72:	f816 1f01 	ldrb.w	r1, [r6, #1]!
34189c76:	3b01      	subs	r3, #1
34189c78:	60a3      	str	r3, [r4, #8]
34189c7a:	2900      	cmp	r1, #0
34189c7c:	d1ed      	bne.n	34189c5a <_puts_r+0x52>
34189c7e:	2b00      	cmp	r3, #0
34189c80:	da11      	bge.n	34189ca6 <_puts_r+0x9e>
34189c82:	4622      	mov	r2, r4
34189c84:	210a      	movs	r1, #10
34189c86:	4628      	mov	r0, r5
34189c88:	f000 f860 	bl	34189d4c <__swbuf_r>
34189c8c:	3001      	adds	r0, #1
34189c8e:	d0d7      	beq.n	34189c40 <_puts_r+0x38>
34189c90:	250a      	movs	r5, #10
34189c92:	e7d7      	b.n	34189c44 <_puts_r+0x3c>
34189c94:	4622      	mov	r2, r4
34189c96:	4628      	mov	r0, r5
34189c98:	f000 f858 	bl	34189d4c <__swbuf_r>
34189c9c:	3001      	adds	r0, #1
34189c9e:	d1e7      	bne.n	34189c70 <_puts_r+0x68>
34189ca0:	e7ce      	b.n	34189c40 <_puts_r+0x38>
34189ca2:	3e01      	subs	r6, #1
34189ca4:	e7e4      	b.n	34189c70 <_puts_r+0x68>
34189ca6:	6823      	ldr	r3, [r4, #0]
34189ca8:	1c5a      	adds	r2, r3, #1
34189caa:	6022      	str	r2, [r4, #0]
34189cac:	220a      	movs	r2, #10
34189cae:	701a      	strb	r2, [r3, #0]
34189cb0:	e7ee      	b.n	34189c90 <_puts_r+0x88>
	...

34189cb4 <puts>:
34189cb4:	4b02      	ldr	r3, [pc, #8]	@ (34189cc0 <puts+0xc>)
34189cb6:	4601      	mov	r1, r0
34189cb8:	6818      	ldr	r0, [r3, #0]
34189cba:	f7ff bfa5 	b.w	34189c08 <_puts_r>
34189cbe:	bf00      	nop
34189cc0:	341c7818 	.word	0x341c7818

34189cc4 <__sread>:
34189cc4:	b510      	push	{r4, lr}
34189cc6:	460c      	mov	r4, r1
34189cc8:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189ccc:	f000 f8fe 	bl	34189ecc <_read_r>
34189cd0:	2800      	cmp	r0, #0
34189cd2:	bfab      	itete	ge
34189cd4:	6d63      	ldrge	r3, [r4, #84]	@ 0x54
34189cd6:	89a3      	ldrhlt	r3, [r4, #12]
34189cd8:	181b      	addge	r3, r3, r0
34189cda:	f423 5380 	biclt.w	r3, r3, #4096	@ 0x1000
34189cde:	bfac      	ite	ge
34189ce0:	6563      	strge	r3, [r4, #84]	@ 0x54
34189ce2:	81a3      	strhlt	r3, [r4, #12]
34189ce4:	bd10      	pop	{r4, pc}

34189ce6 <__swrite>:
34189ce6:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
34189cea:	461f      	mov	r7, r3
34189cec:	898b      	ldrh	r3, [r1, #12]
34189cee:	4605      	mov	r5, r0
34189cf0:	460c      	mov	r4, r1
34189cf2:	05db      	lsls	r3, r3, #23
34189cf4:	4616      	mov	r6, r2
34189cf6:	d505      	bpl.n	34189d04 <__swrite+0x1e>
34189cf8:	2302      	movs	r3, #2
34189cfa:	2200      	movs	r2, #0
34189cfc:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189d00:	f000 f8d2 	bl	34189ea8 <_lseek_r>
34189d04:	89a3      	ldrh	r3, [r4, #12]
34189d06:	4632      	mov	r2, r6
34189d08:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
34189d0c:	4628      	mov	r0, r5
34189d0e:	f423 5380 	bic.w	r3, r3, #4096	@ 0x1000
34189d12:	81a3      	strh	r3, [r4, #12]
34189d14:	463b      	mov	r3, r7
34189d16:	e8bd 41f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, lr}
34189d1a:	f000 b8e9 	b.w	34189ef0 <_write_r>

34189d1e <__sseek>:
34189d1e:	b510      	push	{r4, lr}
34189d20:	460c      	mov	r4, r1
34189d22:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189d26:	f000 f8bf 	bl	34189ea8 <_lseek_r>
34189d2a:	1c42      	adds	r2, r0, #1
34189d2c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189d30:	bf15      	itete	ne
34189d32:	6560      	strne	r0, [r4, #84]	@ 0x54
34189d34:	f423 5380 	biceq.w	r3, r3, #4096	@ 0x1000
34189d38:	f443 5380 	orrne.w	r3, r3, #4096	@ 0x1000
34189d3c:	81a3      	strheq	r3, [r4, #12]
34189d3e:	bf18      	it	ne
34189d40:	81a3      	strhne	r3, [r4, #12]
34189d42:	bd10      	pop	{r4, pc}

34189d44 <__sclose>:
34189d44:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189d48:	f000 b89e 	b.w	34189e88 <_close_r>

34189d4c <__swbuf_r>:
34189d4c:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
34189d4e:	460e      	mov	r6, r1
34189d50:	4614      	mov	r4, r2
34189d52:	4605      	mov	r5, r0
34189d54:	b118      	cbz	r0, 34189d5e <__swbuf_r+0x12>
34189d56:	6a03      	ldr	r3, [r0, #32]
34189d58:	b90b      	cbnz	r3, 34189d5e <__swbuf_r+0x12>
34189d5a:	f7ff ff0d 	bl	34189b78 <__sinit>
34189d5e:	69a3      	ldr	r3, [r4, #24]
34189d60:	60a3      	str	r3, [r4, #8]
34189d62:	89a3      	ldrh	r3, [r4, #12]
34189d64:	071a      	lsls	r2, r3, #28
34189d66:	d501      	bpl.n	34189d6c <__swbuf_r+0x20>
34189d68:	6923      	ldr	r3, [r4, #16]
34189d6a:	b943      	cbnz	r3, 34189d7e <__swbuf_r+0x32>
34189d6c:	4621      	mov	r1, r4
34189d6e:	4628      	mov	r0, r5
34189d70:	f000 f82a 	bl	34189dc8 <__swsetup_r>
34189d74:	b118      	cbz	r0, 34189d7e <__swbuf_r+0x32>
34189d76:	f04f 37ff 	mov.w	r7, #4294967295	@ 0xffffffff
34189d7a:	4638      	mov	r0, r7
34189d7c:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
34189d7e:	6823      	ldr	r3, [r4, #0]
34189d80:	b2f6      	uxtb	r6, r6
34189d82:	6922      	ldr	r2, [r4, #16]
34189d84:	4637      	mov	r7, r6
34189d86:	1a98      	subs	r0, r3, r2
34189d88:	6963      	ldr	r3, [r4, #20]
34189d8a:	4283      	cmp	r3, r0
34189d8c:	dc05      	bgt.n	34189d9a <__swbuf_r+0x4e>
34189d8e:	4621      	mov	r1, r4
34189d90:	4628      	mov	r0, r5
34189d92:	f001 fd29 	bl	3418b7e8 <_fflush_r>
34189d96:	2800      	cmp	r0, #0
34189d98:	d1ed      	bne.n	34189d76 <__swbuf_r+0x2a>
34189d9a:	68a3      	ldr	r3, [r4, #8]
34189d9c:	3b01      	subs	r3, #1
34189d9e:	60a3      	str	r3, [r4, #8]
34189da0:	6823      	ldr	r3, [r4, #0]
34189da2:	1c5a      	adds	r2, r3, #1
34189da4:	6022      	str	r2, [r4, #0]
34189da6:	701e      	strb	r6, [r3, #0]
34189da8:	1c43      	adds	r3, r0, #1
34189daa:	6962      	ldr	r2, [r4, #20]
34189dac:	429a      	cmp	r2, r3
34189dae:	d004      	beq.n	34189dba <__swbuf_r+0x6e>
34189db0:	89a3      	ldrh	r3, [r4, #12]
34189db2:	07db      	lsls	r3, r3, #31
34189db4:	d5e1      	bpl.n	34189d7a <__swbuf_r+0x2e>
34189db6:	2e0a      	cmp	r6, #10
34189db8:	d1df      	bne.n	34189d7a <__swbuf_r+0x2e>
34189dba:	4621      	mov	r1, r4
34189dbc:	4628      	mov	r0, r5
34189dbe:	f001 fd13 	bl	3418b7e8 <_fflush_r>
34189dc2:	2800      	cmp	r0, #0
34189dc4:	d0d9      	beq.n	34189d7a <__swbuf_r+0x2e>
34189dc6:	e7d6      	b.n	34189d76 <__swbuf_r+0x2a>

34189dc8 <__swsetup_r>:
34189dc8:	b538      	push	{r3, r4, r5, lr}
34189dca:	4b28      	ldr	r3, [pc, #160]	@ (34189e6c <__swsetup_r+0xa4>)
34189dcc:	4605      	mov	r5, r0
34189dce:	460c      	mov	r4, r1
34189dd0:	6818      	ldr	r0, [r3, #0]
34189dd2:	b118      	cbz	r0, 34189ddc <__swsetup_r+0x14>
34189dd4:	6a03      	ldr	r3, [r0, #32]
34189dd6:	b90b      	cbnz	r3, 34189ddc <__swsetup_r+0x14>
34189dd8:	f7ff fece 	bl	34189b78 <__sinit>
34189ddc:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189de0:	071a      	lsls	r2, r3, #28
34189de2:	d421      	bmi.n	34189e28 <__swsetup_r+0x60>
34189de4:	06d8      	lsls	r0, r3, #27
34189de6:	d407      	bmi.n	34189df8 <__swsetup_r+0x30>
34189de8:	2209      	movs	r2, #9
34189dea:	602a      	str	r2, [r5, #0]
34189dec:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
34189df0:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189df4:	81a3      	strh	r3, [r4, #12]
34189df6:	e030      	b.n	34189e5a <__swsetup_r+0x92>
34189df8:	0759      	lsls	r1, r3, #29
34189dfa:	d512      	bpl.n	34189e22 <__swsetup_r+0x5a>
34189dfc:	6b61      	ldr	r1, [r4, #52]	@ 0x34
34189dfe:	b141      	cbz	r1, 34189e12 <__swsetup_r+0x4a>
34189e00:	f104 0344 	add.w	r3, r4, #68	@ 0x44
34189e04:	4299      	cmp	r1, r3
34189e06:	d002      	beq.n	34189e0e <__swsetup_r+0x46>
34189e08:	4628      	mov	r0, r5
34189e0a:	f000 fea3 	bl	3418ab54 <_free_r>
34189e0e:	2300      	movs	r3, #0
34189e10:	6363      	str	r3, [r4, #52]	@ 0x34
34189e12:	2200      	movs	r2, #0
34189e14:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189e18:	6062      	str	r2, [r4, #4]
34189e1a:	f023 0324 	bic.w	r3, r3, #36	@ 0x24
34189e1e:	6922      	ldr	r2, [r4, #16]
34189e20:	6022      	str	r2, [r4, #0]
34189e22:	f043 0308 	orr.w	r3, r3, #8
34189e26:	81a3      	strh	r3, [r4, #12]
34189e28:	6922      	ldr	r2, [r4, #16]
34189e2a:	b93a      	cbnz	r2, 34189e3c <__swsetup_r+0x74>
34189e2c:	059a      	lsls	r2, r3, #22
34189e2e:	d501      	bpl.n	34189e34 <__swsetup_r+0x6c>
34189e30:	0618      	lsls	r0, r3, #24
34189e32:	d503      	bpl.n	34189e3c <__swsetup_r+0x74>
34189e34:	4621      	mov	r1, r4
34189e36:	4628      	mov	r0, r5
34189e38:	f001 fd22 	bl	3418b880 <__smakebuf_r>
34189e3c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189e40:	f013 0201 	ands.w	r2, r3, #1
34189e44:	d00a      	beq.n	34189e5c <__swsetup_r+0x94>
34189e46:	2200      	movs	r2, #0
34189e48:	60a2      	str	r2, [r4, #8]
34189e4a:	6962      	ldr	r2, [r4, #20]
34189e4c:	4252      	negs	r2, r2
34189e4e:	61a2      	str	r2, [r4, #24]
34189e50:	6922      	ldr	r2, [r4, #16]
34189e52:	b942      	cbnz	r2, 34189e66 <__swsetup_r+0x9e>
34189e54:	f013 0080 	ands.w	r0, r3, #128	@ 0x80
34189e58:	d1c8      	bne.n	34189dec <__swsetup_r+0x24>
34189e5a:	bd38      	pop	{r3, r4, r5, pc}
34189e5c:	0799      	lsls	r1, r3, #30
34189e5e:	bf58      	it	pl
34189e60:	6962      	ldrpl	r2, [r4, #20]
34189e62:	60a2      	str	r2, [r4, #8]
34189e64:	e7f4      	b.n	34189e50 <__swsetup_r+0x88>
34189e66:	2000      	movs	r0, #0
34189e68:	e7f7      	b.n	34189e5a <__swsetup_r+0x92>
34189e6a:	bf00      	nop
34189e6c:	341c7818 	.word	0x341c7818

34189e70 <memset>:
34189e70:	4402      	add	r2, r0
34189e72:	4603      	mov	r3, r0
34189e74:	4293      	cmp	r3, r2
34189e76:	d100      	bne.n	34189e7a <memset+0xa>
34189e78:	4770      	bx	lr
34189e7a:	f803 1b01 	strb.w	r1, [r3], #1
34189e7e:	e7f9      	b.n	34189e74 <memset+0x4>

34189e80 <_localeconv_r>:
34189e80:	4800      	ldr	r0, [pc, #0]	@ (34189e84 <_localeconv_r+0x4>)
34189e82:	4770      	bx	lr
34189e84:	341c7958 	.word	0x341c7958

34189e88 <_close_r>:
34189e88:	b538      	push	{r3, r4, r5, lr}
34189e8a:	2300      	movs	r3, #0
34189e8c:	4d05      	ldr	r5, [pc, #20]	@ (34189ea4 <_close_r+0x1c>)
34189e8e:	4604      	mov	r4, r0
34189e90:	4608      	mov	r0, r1
34189e92:	602b      	str	r3, [r5, #0]
34189e94:	f7fe fd36 	bl	34188904 <_close>
34189e98:	1c43      	adds	r3, r0, #1
34189e9a:	d102      	bne.n	34189ea2 <_close_r+0x1a>
34189e9c:	682b      	ldr	r3, [r5, #0]
34189e9e:	b103      	cbz	r3, 34189ea2 <_close_r+0x1a>
34189ea0:	6023      	str	r3, [r4, #0]
34189ea2:	bd38      	pop	{r3, r4, r5, pc}
34189ea4:	341d42f0 	.word	0x341d42f0

34189ea8 <_lseek_r>:
34189ea8:	b538      	push	{r3, r4, r5, lr}
34189eaa:	4604      	mov	r4, r0
34189eac:	4d06      	ldr	r5, [pc, #24]	@ (34189ec8 <_lseek_r+0x20>)
34189eae:	4608      	mov	r0, r1
34189eb0:	4611      	mov	r1, r2
34189eb2:	2200      	movs	r2, #0
34189eb4:	602a      	str	r2, [r5, #0]
34189eb6:	461a      	mov	r2, r3
34189eb8:	f7fe fd30 	bl	3418891c <_lseek>
34189ebc:	1c43      	adds	r3, r0, #1
34189ebe:	d102      	bne.n	34189ec6 <_lseek_r+0x1e>
34189ec0:	682b      	ldr	r3, [r5, #0]
34189ec2:	b103      	cbz	r3, 34189ec6 <_lseek_r+0x1e>
34189ec4:	6023      	str	r3, [r4, #0]
34189ec6:	bd38      	pop	{r3, r4, r5, pc}
34189ec8:	341d42f0 	.word	0x341d42f0

34189ecc <_read_r>:
34189ecc:	b538      	push	{r3, r4, r5, lr}
34189ece:	4604      	mov	r4, r0
34189ed0:	4d06      	ldr	r5, [pc, #24]	@ (34189eec <_read_r+0x20>)
34189ed2:	4608      	mov	r0, r1
34189ed4:	4611      	mov	r1, r2
34189ed6:	2200      	movs	r2, #0
34189ed8:	602a      	str	r2, [r5, #0]
34189eda:	461a      	mov	r2, r3
34189edc:	f7fe fcf6 	bl	341888cc <_read>
34189ee0:	1c43      	adds	r3, r0, #1
34189ee2:	d102      	bne.n	34189eea <_read_r+0x1e>
34189ee4:	682b      	ldr	r3, [r5, #0]
34189ee6:	b103      	cbz	r3, 34189eea <_read_r+0x1e>
34189ee8:	6023      	str	r3, [r4, #0]
34189eea:	bd38      	pop	{r3, r4, r5, pc}
34189eec:	341d42f0 	.word	0x341d42f0

34189ef0 <_write_r>:
34189ef0:	b538      	push	{r3, r4, r5, lr}
34189ef2:	4604      	mov	r4, r0
34189ef4:	4d06      	ldr	r5, [pc, #24]	@ (34189f10 <_write_r+0x20>)
34189ef6:	4608      	mov	r0, r1
34189ef8:	4611      	mov	r1, r2
34189efa:	2200      	movs	r2, #0
34189efc:	602a      	str	r2, [r5, #0]
34189efe:	461a      	mov	r2, r3
34189f00:	f7fe fcf2 	bl	341888e8 <_write>
34189f04:	1c43      	adds	r3, r0, #1
34189f06:	d102      	bne.n	34189f0e <_write_r+0x1e>
34189f08:	682b      	ldr	r3, [r5, #0]
34189f0a:	b103      	cbz	r3, 34189f0e <_write_r+0x1e>
34189f0c:	6023      	str	r3, [r4, #0]
34189f0e:	bd38      	pop	{r3, r4, r5, pc}
34189f10:	341d42f0 	.word	0x341d42f0

34189f14 <__errno>:
34189f14:	4b01      	ldr	r3, [pc, #4]	@ (34189f1c <__errno+0x8>)
34189f16:	6818      	ldr	r0, [r3, #0]
34189f18:	4770      	bx	lr
34189f1a:	bf00      	nop
34189f1c:	341c7818 	.word	0x341c7818

34189f20 <__libc_init_array>:
34189f20:	b570      	push	{r4, r5, r6, lr}
34189f22:	4b0d      	ldr	r3, [pc, #52]	@ (34189f58 <__libc_init_array+0x38>)
34189f24:	2600      	movs	r6, #0
34189f26:	4d0d      	ldr	r5, [pc, #52]	@ (34189f5c <__libc_init_array+0x3c>)
34189f28:	1b5b      	subs	r3, r3, r5
34189f2a:	109c      	asrs	r4, r3, #2
34189f2c:	42a6      	cmp	r6, r4
34189f2e:	d109      	bne.n	34189f44 <__libc_init_array+0x24>
34189f30:	4d0b      	ldr	r5, [pc, #44]	@ (34189f60 <__libc_init_array+0x40>)
34189f32:	f001 fdc1 	bl	3418bab8 <_init>
34189f36:	4b0b      	ldr	r3, [pc, #44]	@ (34189f64 <__libc_init_array+0x44>)
34189f38:	2600      	movs	r6, #0
34189f3a:	1b5b      	subs	r3, r3, r5
34189f3c:	109c      	asrs	r4, r3, #2
34189f3e:	42a6      	cmp	r6, r4
34189f40:	d105      	bne.n	34189f4e <__libc_init_array+0x2e>
34189f42:	bd70      	pop	{r4, r5, r6, pc}
34189f44:	f855 3b04 	ldr.w	r3, [r5], #4
34189f48:	3601      	adds	r6, #1
34189f4a:	4798      	blx	r3
34189f4c:	e7ee      	b.n	34189f2c <__libc_init_array+0xc>
34189f4e:	f855 3b04 	ldr.w	r3, [r5], #4
34189f52:	3601      	adds	r6, #1
34189f54:	4798      	blx	r3
34189f56:	e7f2      	b.n	34189f3e <__libc_init_array+0x1e>
34189f58:	3418c02c 	.word	0x3418c02c
34189f5c:	3418c02c 	.word	0x3418c02c
34189f60:	3418c02c 	.word	0x3418c02c
34189f64:	3418c030 	.word	0x3418c030

34189f68 <__retarget_lock_init_recursive>:
34189f68:	4770      	bx	lr

34189f6a <__retarget_lock_acquire_recursive>:
34189f6a:	4770      	bx	lr

34189f6c <__retarget_lock_release_recursive>:
34189f6c:	4770      	bx	lr

34189f6e <memchr>:
34189f6e:	b2c9      	uxtb	r1, r1
34189f70:	4603      	mov	r3, r0
34189f72:	4402      	add	r2, r0
34189f74:	b510      	push	{r4, lr}
34189f76:	4293      	cmp	r3, r2
34189f78:	4618      	mov	r0, r3
34189f7a:	d101      	bne.n	34189f80 <memchr+0x12>
34189f7c:	2000      	movs	r0, #0
34189f7e:	e003      	b.n	34189f88 <memchr+0x1a>
34189f80:	7804      	ldrb	r4, [r0, #0]
34189f82:	3301      	adds	r3, #1
34189f84:	428c      	cmp	r4, r1
34189f86:	d1f6      	bne.n	34189f76 <memchr+0x8>
34189f88:	bd10      	pop	{r4, pc}

34189f8a <memcpy>:
34189f8a:	440a      	add	r2, r1
34189f8c:	1e43      	subs	r3, r0, #1
34189f8e:	4291      	cmp	r1, r2
34189f90:	d100      	bne.n	34189f94 <memcpy+0xa>
34189f92:	4770      	bx	lr
34189f94:	b510      	push	{r4, lr}
34189f96:	f811 4b01 	ldrb.w	r4, [r1], #1
34189f9a:	4291      	cmp	r1, r2
34189f9c:	f803 4f01 	strb.w	r4, [r3, #1]!
34189fa0:	d1f9      	bne.n	34189f96 <memcpy+0xc>
34189fa2:	bd10      	pop	{r4, pc}

34189fa4 <quorem>:
34189fa4:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189fa8:	6903      	ldr	r3, [r0, #16]
34189faa:	4607      	mov	r7, r0
34189fac:	690c      	ldr	r4, [r1, #16]
34189fae:	42a3      	cmp	r3, r4
34189fb0:	f2c0 8083 	blt.w	3418a0ba <quorem+0x116>
34189fb4:	3c01      	subs	r4, #1
34189fb6:	f100 0514 	add.w	r5, r0, #20
34189fba:	f101 0814 	add.w	r8, r1, #20
34189fbe:	00a3      	lsls	r3, r4, #2
34189fc0:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
34189fc4:	eb08 0984 	add.w	r9, r8, r4, lsl #2
34189fc8:	9300      	str	r3, [sp, #0]
34189fca:	eb05 0384 	add.w	r3, r5, r4, lsl #2
34189fce:	9301      	str	r3, [sp, #4]
34189fd0:	f858 3024 	ldr.w	r3, [r8, r4, lsl #2]
34189fd4:	3301      	adds	r3, #1
34189fd6:	429a      	cmp	r2, r3
34189fd8:	fbb2 f6f3 	udiv	r6, r2, r3
34189fdc:	d331      	bcc.n	3418a042 <quorem+0x9e>
34189fde:	f04f 0a00 	mov.w	sl, #0
34189fe2:	46c4      	mov	ip, r8
34189fe4:	46ae      	mov	lr, r5
34189fe6:	46d3      	mov	fp, sl
34189fe8:	f85c 3b04 	ldr.w	r3, [ip], #4
34189fec:	b298      	uxth	r0, r3
34189fee:	45e1      	cmp	r9, ip
34189ff0:	ea4f 4313 	mov.w	r3, r3, lsr #16
34189ff4:	fb06 a000 	mla	r0, r6, r0, sl
34189ff8:	ea4f 4210 	mov.w	r2, r0, lsr #16
34189ffc:	b280      	uxth	r0, r0
34189ffe:	fb06 2303 	mla	r3, r6, r3, r2
3418a002:	f8de 2000 	ldr.w	r2, [lr]
3418a006:	b292      	uxth	r2, r2
3418a008:	ea4f 4a13 	mov.w	sl, r3, lsr #16
3418a00c:	eba2 0200 	sub.w	r2, r2, r0
3418a010:	b29b      	uxth	r3, r3
3418a012:	f8de 0000 	ldr.w	r0, [lr]
3418a016:	445a      	add	r2, fp
3418a018:	ebc3 4322 	rsb	r3, r3, r2, asr #16
3418a01c:	b292      	uxth	r2, r2
3418a01e:	eb03 4310 	add.w	r3, r3, r0, lsr #16
3418a022:	ea42 4203 	orr.w	r2, r2, r3, lsl #16
3418a026:	ea4f 4b23 	mov.w	fp, r3, asr #16
3418a02a:	f84e 2b04 	str.w	r2, [lr], #4
3418a02e:	d2db      	bcs.n	34189fe8 <quorem+0x44>
3418a030:	9b00      	ldr	r3, [sp, #0]
3418a032:	58eb      	ldr	r3, [r5, r3]
3418a034:	b92b      	cbnz	r3, 3418a042 <quorem+0x9e>
3418a036:	9b01      	ldr	r3, [sp, #4]
3418a038:	3b04      	subs	r3, #4
3418a03a:	429d      	cmp	r5, r3
3418a03c:	461a      	mov	r2, r3
3418a03e:	d330      	bcc.n	3418a0a2 <quorem+0xfe>
3418a040:	613c      	str	r4, [r7, #16]
3418a042:	4638      	mov	r0, r7
3418a044:	f001 f902 	bl	3418b24c <__mcmp>
3418a048:	2800      	cmp	r0, #0
3418a04a:	db26      	blt.n	3418a09a <quorem+0xf6>
3418a04c:	4629      	mov	r1, r5
3418a04e:	2000      	movs	r0, #0
3418a050:	f858 2b04 	ldr.w	r2, [r8], #4
3418a054:	f8d1 c000 	ldr.w	ip, [r1]
3418a058:	fa1f fe82 	uxth.w	lr, r2
3418a05c:	45c1      	cmp	r9, r8
3418a05e:	fa1f f38c 	uxth.w	r3, ip
3418a062:	ea4f 4212 	mov.w	r2, r2, lsr #16
3418a066:	eba3 030e 	sub.w	r3, r3, lr
3418a06a:	4403      	add	r3, r0
3418a06c:	ebc2 4223 	rsb	r2, r2, r3, asr #16
3418a070:	b29b      	uxth	r3, r3
3418a072:	eb02 421c 	add.w	r2, r2, ip, lsr #16
3418a076:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
3418a07a:	ea4f 4022 	mov.w	r0, r2, asr #16
3418a07e:	f841 3b04 	str.w	r3, [r1], #4
3418a082:	d2e5      	bcs.n	3418a050 <quorem+0xac>
3418a084:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
3418a088:	eb05 0384 	add.w	r3, r5, r4, lsl #2
3418a08c:	b922      	cbnz	r2, 3418a098 <quorem+0xf4>
3418a08e:	3b04      	subs	r3, #4
3418a090:	429d      	cmp	r5, r3
3418a092:	461a      	mov	r2, r3
3418a094:	d30b      	bcc.n	3418a0ae <quorem+0x10a>
3418a096:	613c      	str	r4, [r7, #16]
3418a098:	3601      	adds	r6, #1
3418a09a:	4630      	mov	r0, r6
3418a09c:	b003      	add	sp, #12
3418a09e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418a0a2:	6812      	ldr	r2, [r2, #0]
3418a0a4:	3b04      	subs	r3, #4
3418a0a6:	2a00      	cmp	r2, #0
3418a0a8:	d1ca      	bne.n	3418a040 <quorem+0x9c>
3418a0aa:	3c01      	subs	r4, #1
3418a0ac:	e7c5      	b.n	3418a03a <quorem+0x96>
3418a0ae:	6812      	ldr	r2, [r2, #0]
3418a0b0:	3b04      	subs	r3, #4
3418a0b2:	2a00      	cmp	r2, #0
3418a0b4:	d1ef      	bne.n	3418a096 <quorem+0xf2>
3418a0b6:	3c01      	subs	r4, #1
3418a0b8:	e7ea      	b.n	3418a090 <quorem+0xec>
3418a0ba:	2000      	movs	r0, #0
3418a0bc:	e7ee      	b.n	3418a09c <quorem+0xf8>
	...

3418a0c0 <_dtoa_r>:
3418a0c0:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418a0c4:	ed2d 8b02 	vpush	{d8}
3418a0c8:	b091      	sub	sp, #68	@ 0x44
3418a0ca:	4681      	mov	r9, r0
3418a0cc:	9207      	str	r2, [sp, #28]
3418a0ce:	69c2      	ldr	r2, [r0, #28]
3418a0d0:	9e1c      	ldr	r6, [sp, #112]	@ 0x70
3418a0d2:	9105      	str	r1, [sp, #20]
3418a0d4:	930d      	str	r3, [sp, #52]	@ 0x34
3418a0d6:	ec55 4b10 	vmov	r4, r5, d0
3418a0da:	ed8d 0b08 	vstr	d0, [sp, #32]
3418a0de:	b982      	cbnz	r2, 3418a102 <_dtoa_r+0x42>
3418a0e0:	2010      	movs	r0, #16
3418a0e2:	f000 fd81 	bl	3418abe8 <malloc>
3418a0e6:	4602      	mov	r2, r0
3418a0e8:	f8c9 001c 	str.w	r0, [r9, #28]
3418a0ec:	b920      	cbnz	r0, 3418a0f8 <_dtoa_r+0x38>
3418a0ee:	4b9e      	ldr	r3, [pc, #632]	@ (3418a368 <_dtoa_r+0x2a8>)
3418a0f0:	21ef      	movs	r1, #239	@ 0xef
3418a0f2:	489e      	ldr	r0, [pc, #632]	@ (3418a36c <_dtoa_r+0x2ac>)
3418a0f4:	f001 fc30 	bl	3418b958 <__assert_func>
3418a0f8:	2300      	movs	r3, #0
3418a0fa:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418a0fe:	6003      	str	r3, [r0, #0]
3418a100:	60c3      	str	r3, [r0, #12]
3418a102:	6811      	ldr	r1, [r2, #0]
3418a104:	b159      	cbz	r1, 3418a11e <_dtoa_r+0x5e>
3418a106:	6852      	ldr	r2, [r2, #4]
3418a108:	2301      	movs	r3, #1
3418a10a:	4648      	mov	r0, r9
3418a10c:	4093      	lsls	r3, r2
3418a10e:	604a      	str	r2, [r1, #4]
3418a110:	608b      	str	r3, [r1, #8]
3418a112:	f000 fe5d 	bl	3418add0 <_Bfree>
3418a116:	f8d9 301c 	ldr.w	r3, [r9, #28]
3418a11a:	2200      	movs	r2, #0
3418a11c:	601a      	str	r2, [r3, #0]
3418a11e:	1e2f      	subs	r7, r5, #0
3418a120:	bfb7      	itett	lt
3418a122:	2301      	movlt	r3, #1
3418a124:	2300      	movge	r3, #0
3418a126:	f027 4700 	biclt.w	r7, r7, #2147483648	@ 0x80000000
3418a12a:	6033      	strlt	r3, [r6, #0]
3418a12c:	bfa8      	it	ge
3418a12e:	6033      	strge	r3, [r6, #0]
3418a130:	4b8f      	ldr	r3, [pc, #572]	@ (3418a370 <_dtoa_r+0x2b0>)
3418a132:	bfb8      	it	lt
3418a134:	9709      	strlt	r7, [sp, #36]	@ 0x24
3418a136:	43bb      	bics	r3, r7
3418a138:	d110      	bne.n	3418a15c <_dtoa_r+0x9c>
3418a13a:	f3c7 0713 	ubfx	r7, r7, #0, #20
3418a13e:	f242 730f 	movw	r3, #9999	@ 0x270f
3418a142:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a144:	4327      	orrs	r7, r4
3418a146:	6013      	str	r3, [r2, #0]
3418a148:	f000 84d3 	beq.w	3418aaf2 <_dtoa_r+0xa32>
3418a14c:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a14e:	4f89      	ldr	r7, [pc, #548]	@ (3418a374 <_dtoa_r+0x2b4>)
3418a150:	2b00      	cmp	r3, #0
3418a152:	f000 84d5 	beq.w	3418ab00 <_dtoa_r+0xa40>
3418a156:	1cfb      	adds	r3, r7, #3
3418a158:	f000 bcd0 	b.w	3418aafc <_dtoa_r+0xa3c>
3418a15c:	ed9d 8b08 	vldr	d8, [sp, #32]
3418a160:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418a164:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a168:	d10a      	bne.n	3418a180 <_dtoa_r+0xc0>
3418a16a:	2301      	movs	r3, #1
3418a16c:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a16e:	6013      	str	r3, [r2, #0]
3418a170:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a172:	b113      	cbz	r3, 3418a17a <_dtoa_r+0xba>
3418a174:	4b80      	ldr	r3, [pc, #512]	@ (3418a378 <_dtoa_r+0x2b8>)
3418a176:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418a178:	6013      	str	r3, [r2, #0]
3418a17a:	4f80      	ldr	r7, [pc, #512]	@ (3418a37c <_dtoa_r+0x2bc>)
3418a17c:	f000 bcc0 	b.w	3418ab00 <_dtoa_r+0xa40>
3418a180:	aa0e      	add	r2, sp, #56	@ 0x38
3418a182:	eeb0 0b48 	vmov.f64	d0, d8
3418a186:	a90f      	add	r1, sp, #60	@ 0x3c
3418a188:	4648      	mov	r0, r9
3418a18a:	f001 f917 	bl	3418b3bc <__d2b>
3418a18e:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418a190:	0d3b      	lsrs	r3, r7, #20
3418a192:	9001      	str	r0, [sp, #4]
3418a194:	d046      	beq.n	3418a224 <_dtoa_r+0x164>
3418a196:	ee18 1a90 	vmov	r1, s17
3418a19a:	eeb0 7b48 	vmov.f64	d7, d8
3418a19e:	f2a3 33ff 	subw	r3, r3, #1023	@ 0x3ff
3418a1a2:	2000      	movs	r0, #0
3418a1a4:	f3c1 0113 	ubfx	r1, r1, #0, #20
3418a1a8:	f041 517f 	orr.w	r1, r1, #1069547520	@ 0x3fc00000
3418a1ac:	f441 1140 	orr.w	r1, r1, #3145728	@ 0x300000
3418a1b0:	eeb7 6b08 	vmov.f64	d6, #120	@ 0x3fc00000  1.5
3418a1b4:	ee07 1a90 	vmov	s15, r1
3418a1b8:	900b      	str	r0, [sp, #44]	@ 0x2c
3418a1ba:	ee37 7b46 	vsub.f64	d7, d7, d6
3418a1be:	ed9f 5b64 	vldr	d5, [pc, #400]	@ 3418a350 <_dtoa_r+0x290>
3418a1c2:	ed9f 6b65 	vldr	d6, [pc, #404]	@ 3418a358 <_dtoa_r+0x298>
3418a1c6:	eea7 6b05 	vfma.f64	d6, d7, d5
3418a1ca:	ee07 3a90 	vmov	s15, r3
3418a1ce:	eeb8 4be7 	vcvt.f64.s32	d4, s15
3418a1d2:	ed9f 5b63 	vldr	d5, [pc, #396]	@ 3418a360 <_dtoa_r+0x2a0>
3418a1d6:	eeb0 7b46 	vmov.f64	d7, d6
3418a1da:	eea4 7b05 	vfma.f64	d7, d4, d5
3418a1de:	eeb5 7bc0 	vcmpe.f64	d7, #0.0
3418a1e2:	eefd 6bc7 	vcvt.s32.f64	s13, d7
3418a1e6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a1ea:	ee16 8a90 	vmov	r8, s13
3418a1ee:	d508      	bpl.n	3418a202 <_dtoa_r+0x142>
3418a1f0:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418a1f4:	eeb4 6b47 	vcmp.f64	d6, d7
3418a1f8:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a1fc:	bf18      	it	ne
3418a1fe:	f108 38ff 	addne.w	r8, r8, #4294967295	@ 0xffffffff
3418a202:	f1b8 0f16 	cmp.w	r8, #22
3418a206:	d82d      	bhi.n	3418a264 <_dtoa_r+0x1a4>
3418a208:	495d      	ldr	r1, [pc, #372]	@ (3418a380 <_dtoa_r+0x2c0>)
3418a20a:	eb01 01c8 	add.w	r1, r1, r8, lsl #3
3418a20e:	ed91 7b00 	vldr	d7, [r1]
3418a212:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a216:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a21a:	d501      	bpl.n	3418a220 <_dtoa_r+0x160>
3418a21c:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
3418a220:	2100      	movs	r1, #0
3418a222:	e020      	b.n	3418a266 <_dtoa_r+0x1a6>
3418a224:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418a226:	2001      	movs	r0, #1
3418a228:	4413      	add	r3, r2
3418a22a:	f203 4132 	addw	r1, r3, #1074	@ 0x432
3418a22e:	2920      	cmp	r1, #32
3418a230:	bfc9      	itett	gt
3418a232:	f1c1 0140 	rsbgt	r1, r1, #64	@ 0x40
3418a236:	f1c1 0120 	rsble	r1, r1, #32
3418a23a:	408f      	lslgt	r7, r1
3418a23c:	f203 4112 	addwgt	r1, r3, #1042	@ 0x412
3418a240:	bfd8      	it	le
3418a242:	fa04 f101 	lslle.w	r1, r4, r1
3418a246:	f103 33ff 	add.w	r3, r3, #4294967295	@ 0xffffffff
3418a24a:	bfc4      	itt	gt
3418a24c:	fa24 f101 	lsrgt.w	r1, r4, r1
3418a250:	4339      	orrgt	r1, r7
3418a252:	ee07 1a90 	vmov	s15, r1
3418a256:	eeb8 7b67 	vcvt.f64.u32	d7, s15
3418a25a:	ee17 1a90 	vmov	r1, s15
3418a25e:	f1a1 71f8 	sub.w	r1, r1, #32505856	@ 0x1f00000
3418a262:	e7a5      	b.n	3418a1b0 <_dtoa_r+0xf0>
3418a264:	2101      	movs	r1, #1
3418a266:	1ad2      	subs	r2, r2, r3
3418a268:	910c      	str	r1, [sp, #48]	@ 0x30
3418a26a:	1e53      	subs	r3, r2, #1
3418a26c:	9304      	str	r3, [sp, #16]
3418a26e:	bf49      	itett	mi
3418a270:	f1c2 0301 	rsbmi	r3, r2, #1
3418a274:	2300      	movpl	r3, #0
3418a276:	9302      	strmi	r3, [sp, #8]
3418a278:	2300      	movmi	r3, #0
3418a27a:	bf54      	ite	pl
3418a27c:	9302      	strpl	r3, [sp, #8]
3418a27e:	9304      	strmi	r3, [sp, #16]
3418a280:	f1b8 0f00 	cmp.w	r8, #0
3418a284:	db16      	blt.n	3418a2b4 <_dtoa_r+0x1f4>
3418a286:	9b04      	ldr	r3, [sp, #16]
3418a288:	f8cd 8028 	str.w	r8, [sp, #40]	@ 0x28
3418a28c:	4443      	add	r3, r8
3418a28e:	9304      	str	r3, [sp, #16]
3418a290:	2300      	movs	r3, #0
3418a292:	9a05      	ldr	r2, [sp, #20]
3418a294:	2a09      	cmp	r2, #9
3418a296:	d843      	bhi.n	3418a320 <_dtoa_r+0x260>
3418a298:	2a05      	cmp	r2, #5
3418a29a:	bfc5      	ittet	gt
3418a29c:	3a04      	subgt	r2, #4
3418a29e:	2400      	movgt	r4, #0
3418a2a0:	2401      	movle	r4, #1
3418a2a2:	9205      	strgt	r2, [sp, #20]
3418a2a4:	9a05      	ldr	r2, [sp, #20]
3418a2a6:	3a02      	subs	r2, #2
3418a2a8:	2a03      	cmp	r2, #3
3418a2aa:	d844      	bhi.n	3418a336 <_dtoa_r+0x276>
3418a2ac:	e8df f002 	tbb	[pc, r2]
3418a2b0:	0b173634 	.word	0x0b173634
3418a2b4:	9b02      	ldr	r3, [sp, #8]
3418a2b6:	2200      	movs	r2, #0
3418a2b8:	eba3 0308 	sub.w	r3, r3, r8
3418a2bc:	920a      	str	r2, [sp, #40]	@ 0x28
3418a2be:	9302      	str	r3, [sp, #8]
3418a2c0:	f1c8 0300 	rsb	r3, r8, #0
3418a2c4:	e7e5      	b.n	3418a292 <_dtoa_r+0x1d2>
3418a2c6:	2201      	movs	r2, #1
3418a2c8:	9206      	str	r2, [sp, #24]
3418a2ca:	9a07      	ldr	r2, [sp, #28]
3418a2cc:	eb08 0b02 	add.w	fp, r8, r2
3418a2d0:	f10b 0a01 	add.w	sl, fp, #1
3418a2d4:	4652      	mov	r2, sl
3418a2d6:	2a01      	cmp	r2, #1
3418a2d8:	bfb8      	it	lt
3418a2da:	2201      	movlt	r2, #1
3418a2dc:	e006      	b.n	3418a2ec <_dtoa_r+0x22c>
3418a2de:	2201      	movs	r2, #1
3418a2e0:	9206      	str	r2, [sp, #24]
3418a2e2:	9a07      	ldr	r2, [sp, #28]
3418a2e4:	2a00      	cmp	r2, #0
3418a2e6:	dd29      	ble.n	3418a33c <_dtoa_r+0x27c>
3418a2e8:	4693      	mov	fp, r2
3418a2ea:	4692      	mov	sl, r2
3418a2ec:	f8d9 501c 	ldr.w	r5, [r9, #28]
3418a2f0:	2100      	movs	r1, #0
3418a2f2:	2004      	movs	r0, #4
3418a2f4:	f100 0614 	add.w	r6, r0, #20
3418a2f8:	4296      	cmp	r6, r2
3418a2fa:	d926      	bls.n	3418a34a <_dtoa_r+0x28a>
3418a2fc:	4648      	mov	r0, r9
3418a2fe:	6069      	str	r1, [r5, #4]
3418a300:	9303      	str	r3, [sp, #12]
3418a302:	f000 fd27 	bl	3418ad54 <_Balloc>
3418a306:	9b03      	ldr	r3, [sp, #12]
3418a308:	4607      	mov	r7, r0
3418a30a:	2800      	cmp	r0, #0
3418a30c:	d13c      	bne.n	3418a388 <_dtoa_r+0x2c8>
3418a30e:	4b1d      	ldr	r3, [pc, #116]	@ (3418a384 <_dtoa_r+0x2c4>)
3418a310:	4602      	mov	r2, r0
3418a312:	f240 11af 	movw	r1, #431	@ 0x1af
3418a316:	e6ec      	b.n	3418a0f2 <_dtoa_r+0x32>
3418a318:	2200      	movs	r2, #0
3418a31a:	e7e1      	b.n	3418a2e0 <_dtoa_r+0x220>
3418a31c:	2200      	movs	r2, #0
3418a31e:	e7d3      	b.n	3418a2c8 <_dtoa_r+0x208>
3418a320:	2401      	movs	r4, #1
3418a322:	2200      	movs	r2, #0
3418a324:	e9cd 2405 	strd	r2, r4, [sp, #20]
3418a328:	f04f 3bff 	mov.w	fp, #4294967295	@ 0xffffffff
3418a32c:	2100      	movs	r1, #0
3418a32e:	2212      	movs	r2, #18
3418a330:	46da      	mov	sl, fp
3418a332:	9107      	str	r1, [sp, #28]
3418a334:	e7da      	b.n	3418a2ec <_dtoa_r+0x22c>
3418a336:	2201      	movs	r2, #1
3418a338:	9206      	str	r2, [sp, #24]
3418a33a:	e7f5      	b.n	3418a328 <_dtoa_r+0x268>
3418a33c:	f04f 0b01 	mov.w	fp, #1
3418a340:	46da      	mov	sl, fp
3418a342:	465a      	mov	r2, fp
3418a344:	f8cd b01c 	str.w	fp, [sp, #28]
3418a348:	e7d0      	b.n	3418a2ec <_dtoa_r+0x22c>
3418a34a:	3101      	adds	r1, #1
3418a34c:	0040      	lsls	r0, r0, #1
3418a34e:	e7d1      	b.n	3418a2f4 <_dtoa_r+0x234>
3418a350:	636f4361 	.word	0x636f4361
3418a354:	3fd287a7 	.word	0x3fd287a7
3418a358:	8b60c8b3 	.word	0x8b60c8b3
3418a35c:	3fc68a28 	.word	0x3fc68a28
3418a360:	509f79fb 	.word	0x509f79fb
3418a364:	3fd34413 	.word	0x3fd34413
3418a368:	3418bcf3 	.word	0x3418bcf3
3418a36c:	3418bd0a 	.word	0x3418bd0a
3418a370:	7ff00000 	.word	0x7ff00000
3418a374:	3418bcef 	.word	0x3418bcef
3418a378:	3418bcc3 	.word	0x3418bcc3
3418a37c:	3418bcc2 	.word	0x3418bcc2
3418a380:	3418be58 	.word	0x3418be58
3418a384:	3418bd62 	.word	0x3418bd62
3418a388:	f8d9 201c 	ldr.w	r2, [r9, #28]
3418a38c:	f1ba 0f0e 	cmp.w	sl, #14
3418a390:	6010      	str	r0, [r2, #0]
3418a392:	d860      	bhi.n	3418a456 <_dtoa_r+0x396>
3418a394:	2c00      	cmp	r4, #0
3418a396:	d05e      	beq.n	3418a456 <_dtoa_r+0x396>
3418a398:	f1b8 0f00 	cmp.w	r8, #0
3418a39c:	f340 80a5 	ble.w	3418a4ea <_dtoa_r+0x42a>
3418a3a0:	f008 010f 	and.w	r1, r8, #15
3418a3a4:	4abd      	ldr	r2, [pc, #756]	@ (3418a69c <_dtoa_r+0x5dc>)
3418a3a6:	f418 7f80 	tst.w	r8, #256	@ 0x100
3418a3aa:	eb02 02c1 	add.w	r2, r2, r1, lsl #3
3418a3ae:	ea4f 1128 	mov.w	r1, r8, asr #4
3418a3b2:	ed92 6b00 	vldr	d6, [r2]
3418a3b6:	f000 808a 	beq.w	3418a4ce <_dtoa_r+0x40e>
3418a3ba:	4ab9      	ldr	r2, [pc, #740]	@ (3418a6a0 <_dtoa_r+0x5e0>)
3418a3bc:	f001 010f 	and.w	r1, r1, #15
3418a3c0:	ed92 7b08 	vldr	d7, [r2, #32]
3418a3c4:	2203      	movs	r2, #3
3418a3c6:	ee88 5b07 	vdiv.f64	d5, d8, d7
3418a3ca:	48b5      	ldr	r0, [pc, #724]	@ (3418a6a0 <_dtoa_r+0x5e0>)
3418a3cc:	2900      	cmp	r1, #0
3418a3ce:	f040 8082 	bne.w	3418a4d6 <_dtoa_r+0x416>
3418a3d2:	ee85 7b06 	vdiv.f64	d7, d5, d6
3418a3d6:	990c      	ldr	r1, [sp, #48]	@ 0x30
3418a3d8:	2900      	cmp	r1, #0
3418a3da:	f000 80ac 	beq.w	3418a536 <_dtoa_r+0x476>
3418a3de:	eeb7 6b00 	vmov.f64	d6, #112	@ 0x3f800000  1.0
3418a3e2:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a3e6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a3ea:	f140 80a4 	bpl.w	3418a536 <_dtoa_r+0x476>
3418a3ee:	f1ba 0f00 	cmp.w	sl, #0
3418a3f2:	f000 80a0 	beq.w	3418a536 <_dtoa_r+0x476>
3418a3f6:	f1bb 0f00 	cmp.w	fp, #0
3418a3fa:	dd2c      	ble.n	3418a456 <_dtoa_r+0x396>
3418a3fc:	eeb2 6b04 	vmov.f64	d6, #36	@ 0x41200000  10.0
3418a400:	f108 31ff 	add.w	r1, r8, #4294967295	@ 0xffffffff
3418a404:	3201      	adds	r2, #1
3418a406:	465e      	mov	r6, fp
3418a408:	9103      	str	r1, [sp, #12]
3418a40a:	ee27 7b06 	vmul.f64	d7, d7, d6
3418a40e:	ee06 2a90 	vmov	s13, r2
3418a412:	eeb1 5b0c 	vmov.f64	d5, #28	@ 0x40e00000  7.0
3418a416:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418a41a:	eea6 5b07 	vfma.f64	d5, d6, d7
3418a41e:	ee15 2a90 	vmov	r2, s11
3418a422:	ec51 0b15 	vmov	r0, r1, d5
3418a426:	f1a2 7150 	sub.w	r1, r2, #54525952	@ 0x3400000
3418a42a:	ec41 0b16 	vmov	d6, r0, r1
3418a42e:	2e00      	cmp	r6, #0
3418a430:	f040 8085 	bne.w	3418a53e <_dtoa_r+0x47e>
3418a434:	eeb1 5b04 	vmov.f64	d5, #20	@ 0x40a00000  5.0
3418a438:	ee37 7b45 	vsub.f64	d7, d7, d5
3418a43c:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a440:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a444:	f300 8263 	bgt.w	3418a90e <_dtoa_r+0x84e>
3418a448:	eeb1 6b46 	vneg.f64	d6, d6
3418a44c:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a450:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a454:	d41f      	bmi.n	3418a496 <_dtoa_r+0x3d6>
3418a456:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
3418a458:	2a00      	cmp	r2, #0
3418a45a:	f2c0 8123 	blt.w	3418a6a4 <_dtoa_r+0x5e4>
3418a45e:	f1b8 0f0e 	cmp.w	r8, #14
3418a462:	f300 811f 	bgt.w	3418a6a4 <_dtoa_r+0x5e4>
3418a466:	4b8d      	ldr	r3, [pc, #564]	@ (3418a69c <_dtoa_r+0x5dc>)
3418a468:	eb03 03c8 	add.w	r3, r3, r8, lsl #3
3418a46c:	ed93 7b00 	vldr	d7, [r3]
3418a470:	9b07      	ldr	r3, [sp, #28]
3418a472:	2b00      	cmp	r3, #0
3418a474:	f280 80c5 	bge.w	3418a602 <_dtoa_r+0x542>
3418a478:	f1ba 0f00 	cmp.w	sl, #0
3418a47c:	f300 80c1 	bgt.w	3418a602 <_dtoa_r+0x542>
3418a480:	d109      	bne.n	3418a496 <_dtoa_r+0x3d6>
3418a482:	eeb1 6b04 	vmov.f64	d6, #20	@ 0x40a00000  5.0
3418a486:	ee27 7b06 	vmul.f64	d7, d7, d6
3418a48a:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a48e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a492:	f200 8239 	bhi.w	3418a908 <_dtoa_r+0x848>
3418a496:	2600      	movs	r6, #0
3418a498:	4634      	mov	r4, r6
3418a49a:	9b07      	ldr	r3, [sp, #28]
3418a49c:	463d      	mov	r5, r7
3418a49e:	43db      	mvns	r3, r3
3418a4a0:	9303      	str	r3, [sp, #12]
3418a4a2:	46a0      	mov	r8, r4
3418a4a4:	2400      	movs	r4, #0
3418a4a6:	4631      	mov	r1, r6
3418a4a8:	4648      	mov	r0, r9
3418a4aa:	f000 fc91 	bl	3418add0 <_Bfree>
3418a4ae:	f1b8 0f00 	cmp.w	r8, #0
3418a4b2:	f000 80a0 	beq.w	3418a5f6 <_dtoa_r+0x536>
3418a4b6:	b12c      	cbz	r4, 3418a4c4 <_dtoa_r+0x404>
3418a4b8:	4544      	cmp	r4, r8
3418a4ba:	d003      	beq.n	3418a4c4 <_dtoa_r+0x404>
3418a4bc:	4621      	mov	r1, r4
3418a4be:	4648      	mov	r0, r9
3418a4c0:	f000 fc86 	bl	3418add0 <_Bfree>
3418a4c4:	4641      	mov	r1, r8
3418a4c6:	4648      	mov	r0, r9
3418a4c8:	f000 fc82 	bl	3418add0 <_Bfree>
3418a4cc:	e093      	b.n	3418a5f6 <_dtoa_r+0x536>
3418a4ce:	eeb0 5b48 	vmov.f64	d5, d8
3418a4d2:	2202      	movs	r2, #2
3418a4d4:	e779      	b.n	3418a3ca <_dtoa_r+0x30a>
3418a4d6:	07ce      	lsls	r6, r1, #31
3418a4d8:	d504      	bpl.n	3418a4e4 <_dtoa_r+0x424>
3418a4da:	3201      	adds	r2, #1
3418a4dc:	ed90 7b00 	vldr	d7, [r0]
3418a4e0:	ee26 6b07 	vmul.f64	d6, d6, d7
3418a4e4:	1049      	asrs	r1, r1, #1
3418a4e6:	3008      	adds	r0, #8
3418a4e8:	e770      	b.n	3418a3cc <_dtoa_r+0x30c>
3418a4ea:	d020      	beq.n	3418a52e <_dtoa_r+0x46e>
3418a4ec:	f1c8 0100 	rsb	r1, r8, #0
3418a4f0:	4a6a      	ldr	r2, [pc, #424]	@ (3418a69c <_dtoa_r+0x5dc>)
3418a4f2:	2400      	movs	r4, #0
3418a4f4:	f001 000f 	and.w	r0, r1, #15
3418a4f8:	1109      	asrs	r1, r1, #4
3418a4fa:	eb02 02c0 	add.w	r2, r2, r0, lsl #3
3418a4fe:	4868      	ldr	r0, [pc, #416]	@ (3418a6a0 <_dtoa_r+0x5e0>)
3418a500:	ed92 7b00 	vldr	d7, [r2]
3418a504:	2202      	movs	r2, #2
3418a506:	ee28 7b07 	vmul.f64	d7, d8, d7
3418a50a:	eeb0 6b47 	vmov.f64	d6, d7
3418a50e:	b919      	cbnz	r1, 3418a518 <_dtoa_r+0x458>
3418a510:	2c00      	cmp	r4, #0
3418a512:	fe07 7b06 	vseleq.f64	d7, d7, d6
3418a516:	e75e      	b.n	3418a3d6 <_dtoa_r+0x316>
3418a518:	07cd      	lsls	r5, r1, #31
3418a51a:	d505      	bpl.n	3418a528 <_dtoa_r+0x468>
3418a51c:	3201      	adds	r2, #1
3418a51e:	2401      	movs	r4, #1
3418a520:	ed90 5b00 	vldr	d5, [r0]
3418a524:	ee26 6b05 	vmul.f64	d6, d6, d5
3418a528:	1049      	asrs	r1, r1, #1
3418a52a:	3008      	adds	r0, #8
3418a52c:	e7ef      	b.n	3418a50e <_dtoa_r+0x44e>
3418a52e:	eeb0 7b48 	vmov.f64	d7, d8
3418a532:	2202      	movs	r2, #2
3418a534:	e74f      	b.n	3418a3d6 <_dtoa_r+0x316>
3418a536:	4656      	mov	r6, sl
3418a538:	f8cd 800c 	str.w	r8, [sp, #12]
3418a53c:	e767      	b.n	3418a40e <_dtoa_r+0x34e>
3418a53e:	4a57      	ldr	r2, [pc, #348]	@ (3418a69c <_dtoa_r+0x5dc>)
3418a540:	19b9      	adds	r1, r7, r6
3418a542:	eb02 02c6 	add.w	r2, r2, r6, lsl #3
3418a546:	ed12 4b02 	vldr	d4, [r2, #-8]
3418a54a:	9a06      	ldr	r2, [sp, #24]
3418a54c:	b34a      	cbz	r2, 3418a5a2 <_dtoa_r+0x4e2>
3418a54e:	eeb6 3b00 	vmov.f64	d3, #96	@ 0x3f000000  0.5
3418a552:	463d      	mov	r5, r7
3418a554:	eeb7 2b00 	vmov.f64	d2, #112	@ 0x3f800000  1.0
3418a558:	ee83 5b04 	vdiv.f64	d5, d3, d4
3418a55c:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418a560:	ee35 6b46 	vsub.f64	d6, d5, d6
3418a564:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418a568:	eeb8 5be4 	vcvt.f64.s32	d5, s9
3418a56c:	ee14 2a90 	vmov	r2, s9
3418a570:	3230      	adds	r2, #48	@ 0x30
3418a572:	ee37 7b45 	vsub.f64	d7, d7, d5
3418a576:	f805 2b01 	strb.w	r2, [r5], #1
3418a57a:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a57e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a582:	d438      	bmi.n	3418a5f6 <_dtoa_r+0x536>
3418a584:	ee32 5b47 	vsub.f64	d5, d2, d7
3418a588:	eeb4 5bc6 	vcmpe.f64	d5, d6
3418a58c:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a590:	d46c      	bmi.n	3418a66c <_dtoa_r+0x5ac>
3418a592:	428d      	cmp	r5, r1
3418a594:	f43f af5f 	beq.w	3418a456 <_dtoa_r+0x396>
3418a598:	ee26 6b03 	vmul.f64	d6, d6, d3
3418a59c:	ee27 7b03 	vmul.f64	d7, d7, d3
3418a5a0:	e7e0      	b.n	3418a564 <_dtoa_r+0x4a4>
3418a5a2:	ee24 5b06 	vmul.f64	d5, d4, d6
3418a5a6:	4638      	mov	r0, r7
3418a5a8:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418a5ac:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418a5b0:	ee14 2a90 	vmov	r2, s9
3418a5b4:	eeb8 6be4 	vcvt.f64.s32	d6, s9
3418a5b8:	3230      	adds	r2, #48	@ 0x30
3418a5ba:	ee37 7b46 	vsub.f64	d7, d7, d6
3418a5be:	f800 2b01 	strb.w	r2, [r0], #1
3418a5c2:	4288      	cmp	r0, r1
3418a5c4:	d11a      	bne.n	3418a5fc <_dtoa_r+0x53c>
3418a5c6:	eeb6 6b00 	vmov.f64	d6, #96	@ 0x3f000000  0.5
3418a5ca:	19bd      	adds	r5, r7, r6
3418a5cc:	ee35 4b06 	vadd.f64	d4, d5, d6
3418a5d0:	eeb4 7bc4 	vcmpe.f64	d7, d4
3418a5d4:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a5d8:	dc48      	bgt.n	3418a66c <_dtoa_r+0x5ac>
3418a5da:	ee36 6b45 	vsub.f64	d6, d6, d5
3418a5de:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a5e2:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a5e6:	f57f af36 	bpl.w	3418a456 <_dtoa_r+0x396>
3418a5ea:	462b      	mov	r3, r5
3418a5ec:	f815 2d01 	ldrb.w	r2, [r5, #-1]!
3418a5f0:	2a30      	cmp	r2, #48	@ 0x30
3418a5f2:	d0fa      	beq.n	3418a5ea <_dtoa_r+0x52a>
3418a5f4:	461d      	mov	r5, r3
3418a5f6:	f8dd 800c 	ldr.w	r8, [sp, #12]
3418a5fa:	e025      	b.n	3418a648 <_dtoa_r+0x588>
3418a5fc:	ee27 7b03 	vmul.f64	d7, d7, d3
3418a600:	e7d4      	b.n	3418a5ac <_dtoa_r+0x4ec>
3418a602:	eeb2 5b04 	vmov.f64	d5, #36	@ 0x41200000  10.0
3418a606:	463d      	mov	r5, r7
3418a608:	ee88 6b07 	vdiv.f64	d6, d8, d7
3418a60c:	eebd 6bc6 	vcvt.s32.f64	s12, d6
3418a610:	ee16 3a10 	vmov	r3, s12
3418a614:	eeb8 4bc6 	vcvt.f64.s32	d4, s12
3418a618:	3330      	adds	r3, #48	@ 0x30
3418a61a:	eea4 8b47 	vfms.f64	d8, d4, d7
3418a61e:	f805 3b01 	strb.w	r3, [r5], #1
3418a622:	1beb      	subs	r3, r5, r7
3418a624:	459a      	cmp	sl, r3
3418a626:	d130      	bne.n	3418a68a <_dtoa_r+0x5ca>
3418a628:	ee38 8b08 	vadd.f64	d8, d8, d8
3418a62c:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a630:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a634:	dc18      	bgt.n	3418a668 <_dtoa_r+0x5a8>
3418a636:	eeb4 8b47 	vcmp.f64	d8, d7
3418a63a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a63e:	d103      	bne.n	3418a648 <_dtoa_r+0x588>
3418a640:	ee16 3a10 	vmov	r3, s12
3418a644:	07db      	lsls	r3, r3, #31
3418a646:	d40f      	bmi.n	3418a668 <_dtoa_r+0x5a8>
3418a648:	9901      	ldr	r1, [sp, #4]
3418a64a:	4648      	mov	r0, r9
3418a64c:	f000 fbc0 	bl	3418add0 <_Bfree>
3418a650:	2300      	movs	r3, #0
3418a652:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a654:	702b      	strb	r3, [r5, #0]
3418a656:	f108 0301 	add.w	r3, r8, #1
3418a65a:	6013      	str	r3, [r2, #0]
3418a65c:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a65e:	2b00      	cmp	r3, #0
3418a660:	f000 824e 	beq.w	3418ab00 <_dtoa_r+0xa40>
3418a664:	601d      	str	r5, [r3, #0]
3418a666:	e24b      	b.n	3418ab00 <_dtoa_r+0xa40>
3418a668:	f8cd 800c 	str.w	r8, [sp, #12]
3418a66c:	462b      	mov	r3, r5
3418a66e:	461d      	mov	r5, r3
3418a670:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418a674:	2a39      	cmp	r2, #57	@ 0x39
3418a676:	d105      	bne.n	3418a684 <_dtoa_r+0x5c4>
3418a678:	429f      	cmp	r7, r3
3418a67a:	d1f8      	bne.n	3418a66e <_dtoa_r+0x5ae>
3418a67c:	9a03      	ldr	r2, [sp, #12]
3418a67e:	3201      	adds	r2, #1
3418a680:	9203      	str	r2, [sp, #12]
3418a682:	2230      	movs	r2, #48	@ 0x30
3418a684:	3201      	adds	r2, #1
3418a686:	701a      	strb	r2, [r3, #0]
3418a688:	e7b5      	b.n	3418a5f6 <_dtoa_r+0x536>
3418a68a:	ee28 8b05 	vmul.f64	d8, d8, d5
3418a68e:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418a692:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a696:	d1b7      	bne.n	3418a608 <_dtoa_r+0x548>
3418a698:	e7d6      	b.n	3418a648 <_dtoa_r+0x588>
3418a69a:	bf00      	nop
3418a69c:	3418be58 	.word	0x3418be58
3418a6a0:	3418be30 	.word	0x3418be30
3418a6a4:	9906      	ldr	r1, [sp, #24]
3418a6a6:	2900      	cmp	r1, #0
3418a6a8:	f000 80ea 	beq.w	3418a880 <_dtoa_r+0x7c0>
3418a6ac:	9905      	ldr	r1, [sp, #20]
3418a6ae:	2901      	cmp	r1, #1
3418a6b0:	f300 80cc 	bgt.w	3418a84c <_dtoa_r+0x78c>
3418a6b4:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418a6b6:	2900      	cmp	r1, #0
3418a6b8:	f000 80c4 	beq.w	3418a844 <_dtoa_r+0x784>
3418a6bc:	f202 4233 	addw	r2, r2, #1075	@ 0x433
3418a6c0:	461e      	mov	r6, r3
3418a6c2:	9d02      	ldr	r5, [sp, #8]
3418a6c4:	9303      	str	r3, [sp, #12]
3418a6c6:	2101      	movs	r1, #1
3418a6c8:	9b02      	ldr	r3, [sp, #8]
3418a6ca:	4648      	mov	r0, r9
3418a6cc:	4413      	add	r3, r2
3418a6ce:	9302      	str	r3, [sp, #8]
3418a6d0:	9b04      	ldr	r3, [sp, #16]
3418a6d2:	4413      	add	r3, r2
3418a6d4:	9304      	str	r3, [sp, #16]
3418a6d6:	f000 fc31 	bl	3418af3c <__i2b>
3418a6da:	9b03      	ldr	r3, [sp, #12]
3418a6dc:	4604      	mov	r4, r0
3418a6de:	b165      	cbz	r5, 3418a6fa <_dtoa_r+0x63a>
3418a6e0:	9a04      	ldr	r2, [sp, #16]
3418a6e2:	2a00      	cmp	r2, #0
3418a6e4:	dd09      	ble.n	3418a6fa <_dtoa_r+0x63a>
3418a6e6:	42aa      	cmp	r2, r5
3418a6e8:	9902      	ldr	r1, [sp, #8]
3418a6ea:	bfa8      	it	ge
3418a6ec:	462a      	movge	r2, r5
3418a6ee:	1a89      	subs	r1, r1, r2
3418a6f0:	1aad      	subs	r5, r5, r2
3418a6f2:	9102      	str	r1, [sp, #8]
3418a6f4:	9904      	ldr	r1, [sp, #16]
3418a6f6:	1a8a      	subs	r2, r1, r2
3418a6f8:	9204      	str	r2, [sp, #16]
3418a6fa:	b30b      	cbz	r3, 3418a740 <_dtoa_r+0x680>
3418a6fc:	9a06      	ldr	r2, [sp, #24]
3418a6fe:	2a00      	cmp	r2, #0
3418a700:	f000 80c5 	beq.w	3418a88e <_dtoa_r+0x7ce>
3418a704:	2e00      	cmp	r6, #0
3418a706:	f000 80bf 	beq.w	3418a888 <_dtoa_r+0x7c8>
3418a70a:	4621      	mov	r1, r4
3418a70c:	4632      	mov	r2, r6
3418a70e:	4648      	mov	r0, r9
3418a710:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a712:	f000 fcd3 	bl	3418b0bc <__pow5mult>
3418a716:	9a01      	ldr	r2, [sp, #4]
3418a718:	4601      	mov	r1, r0
3418a71a:	4604      	mov	r4, r0
3418a71c:	4648      	mov	r0, r9
3418a71e:	f000 fc23 	bl	3418af68 <__multiply>
3418a722:	9901      	ldr	r1, [sp, #4]
3418a724:	9003      	str	r0, [sp, #12]
3418a726:	4648      	mov	r0, r9
3418a728:	f000 fb52 	bl	3418add0 <_Bfree>
3418a72c:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418a72e:	1b9b      	subs	r3, r3, r6
3418a730:	f000 80b0 	beq.w	3418a894 <_dtoa_r+0x7d4>
3418a734:	461a      	mov	r2, r3
3418a736:	9903      	ldr	r1, [sp, #12]
3418a738:	4648      	mov	r0, r9
3418a73a:	f000 fcbf 	bl	3418b0bc <__pow5mult>
3418a73e:	9001      	str	r0, [sp, #4]
3418a740:	2101      	movs	r1, #1
3418a742:	4648      	mov	r0, r9
3418a744:	f000 fbfa 	bl	3418af3c <__i2b>
3418a748:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a74a:	4606      	mov	r6, r0
3418a74c:	2b00      	cmp	r3, #0
3418a74e:	f000 81dd 	beq.w	3418ab0c <_dtoa_r+0xa4c>
3418a752:	461a      	mov	r2, r3
3418a754:	4601      	mov	r1, r0
3418a756:	4648      	mov	r0, r9
3418a758:	f000 fcb0 	bl	3418b0bc <__pow5mult>
3418a75c:	9b05      	ldr	r3, [sp, #20]
3418a75e:	4606      	mov	r6, r0
3418a760:	2b01      	cmp	r3, #1
3418a762:	f300 80a0 	bgt.w	3418a8a6 <_dtoa_r+0x7e6>
3418a766:	9b08      	ldr	r3, [sp, #32]
3418a768:	2b00      	cmp	r3, #0
3418a76a:	f040 8096 	bne.w	3418a89a <_dtoa_r+0x7da>
3418a76e:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418a770:	f3c3 0213 	ubfx	r2, r3, #0, #20
3418a774:	2a00      	cmp	r2, #0
3418a776:	f040 8092 	bne.w	3418a89e <_dtoa_r+0x7de>
3418a77a:	f023 4200 	bic.w	r2, r3, #2147483648	@ 0x80000000
3418a77e:	0d12      	lsrs	r2, r2, #20
3418a780:	0512      	lsls	r2, r2, #20
3418a782:	2a00      	cmp	r2, #0
3418a784:	f000 808d 	beq.w	3418a8a2 <_dtoa_r+0x7e2>
3418a788:	9b02      	ldr	r3, [sp, #8]
3418a78a:	3301      	adds	r3, #1
3418a78c:	9302      	str	r3, [sp, #8]
3418a78e:	9b04      	ldr	r3, [sp, #16]
3418a790:	3301      	adds	r3, #1
3418a792:	9304      	str	r3, [sp, #16]
3418a794:	2301      	movs	r3, #1
3418a796:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a798:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a79a:	2b00      	cmp	r3, #0
3418a79c:	f000 81bc 	beq.w	3418ab18 <_dtoa_r+0xa58>
3418a7a0:	6932      	ldr	r2, [r6, #16]
3418a7a2:	eb06 0282 	add.w	r2, r6, r2, lsl #2
3418a7a6:	6910      	ldr	r0, [r2, #16]
3418a7a8:	f000 fb7c 	bl	3418aea4 <__hi0bits>
3418a7ac:	f1c0 0020 	rsb	r0, r0, #32
3418a7b0:	9b04      	ldr	r3, [sp, #16]
3418a7b2:	4418      	add	r0, r3
3418a7b4:	f010 001f 	ands.w	r0, r0, #31
3418a7b8:	f000 8081 	beq.w	3418a8be <_dtoa_r+0x7fe>
3418a7bc:	f1c0 0220 	rsb	r2, r0, #32
3418a7c0:	2a04      	cmp	r2, #4
3418a7c2:	dd73      	ble.n	3418a8ac <_dtoa_r+0x7ec>
3418a7c4:	f1c0 001c 	rsb	r0, r0, #28
3418a7c8:	9b02      	ldr	r3, [sp, #8]
3418a7ca:	4403      	add	r3, r0
3418a7cc:	4405      	add	r5, r0
3418a7ce:	9302      	str	r3, [sp, #8]
3418a7d0:	9b04      	ldr	r3, [sp, #16]
3418a7d2:	4403      	add	r3, r0
3418a7d4:	9304      	str	r3, [sp, #16]
3418a7d6:	9b02      	ldr	r3, [sp, #8]
3418a7d8:	2b00      	cmp	r3, #0
3418a7da:	dd05      	ble.n	3418a7e8 <_dtoa_r+0x728>
3418a7dc:	461a      	mov	r2, r3
3418a7de:	9901      	ldr	r1, [sp, #4]
3418a7e0:	4648      	mov	r0, r9
3418a7e2:	f000 fcc7 	bl	3418b174 <__lshift>
3418a7e6:	9001      	str	r0, [sp, #4]
3418a7e8:	9b04      	ldr	r3, [sp, #16]
3418a7ea:	2b00      	cmp	r3, #0
3418a7ec:	dd05      	ble.n	3418a7fa <_dtoa_r+0x73a>
3418a7ee:	4631      	mov	r1, r6
3418a7f0:	461a      	mov	r2, r3
3418a7f2:	4648      	mov	r0, r9
3418a7f4:	f000 fcbe 	bl	3418b174 <__lshift>
3418a7f8:	4606      	mov	r6, r0
3418a7fa:	9b0c      	ldr	r3, [sp, #48]	@ 0x30
3418a7fc:	2b00      	cmp	r3, #0
3418a7fe:	d060      	beq.n	3418a8c2 <_dtoa_r+0x802>
3418a800:	4631      	mov	r1, r6
3418a802:	9801      	ldr	r0, [sp, #4]
3418a804:	f000 fd22 	bl	3418b24c <__mcmp>
3418a808:	2800      	cmp	r0, #0
3418a80a:	da5a      	bge.n	3418a8c2 <_dtoa_r+0x802>
3418a80c:	f108 33ff 	add.w	r3, r8, #4294967295	@ 0xffffffff
3418a810:	220a      	movs	r2, #10
3418a812:	9901      	ldr	r1, [sp, #4]
3418a814:	4648      	mov	r0, r9
3418a816:	9303      	str	r3, [sp, #12]
3418a818:	2300      	movs	r3, #0
3418a81a:	f000 fafb 	bl	3418ae14 <__multadd>
3418a81e:	9b06      	ldr	r3, [sp, #24]
3418a820:	9001      	str	r0, [sp, #4]
3418a822:	2b00      	cmp	r3, #0
3418a824:	f000 817a 	beq.w	3418ab1c <_dtoa_r+0xa5c>
3418a828:	4621      	mov	r1, r4
3418a82a:	2300      	movs	r3, #0
3418a82c:	220a      	movs	r2, #10
3418a82e:	4648      	mov	r0, r9
3418a830:	f000 faf0 	bl	3418ae14 <__multadd>
3418a834:	f1bb 0f00 	cmp.w	fp, #0
3418a838:	4604      	mov	r4, r0
3418a83a:	dc6e      	bgt.n	3418a91a <_dtoa_r+0x85a>
3418a83c:	9b05      	ldr	r3, [sp, #20]
3418a83e:	2b02      	cmp	r3, #2
3418a840:	dc48      	bgt.n	3418a8d4 <_dtoa_r+0x814>
3418a842:	e06a      	b.n	3418a91a <_dtoa_r+0x85a>
3418a844:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418a846:	f1c2 0236 	rsb	r2, r2, #54	@ 0x36
3418a84a:	e739      	b.n	3418a6c0 <_dtoa_r+0x600>
3418a84c:	f10a 36ff 	add.w	r6, sl, #4294967295	@ 0xffffffff
3418a850:	42b3      	cmp	r3, r6
3418a852:	db07      	blt.n	3418a864 <_dtoa_r+0x7a4>
3418a854:	f1ba 0f00 	cmp.w	sl, #0
3418a858:	eba3 0606 	sub.w	r6, r3, r6
3418a85c:	db0b      	blt.n	3418a876 <_dtoa_r+0x7b6>
3418a85e:	9d02      	ldr	r5, [sp, #8]
3418a860:	4652      	mov	r2, sl
3418a862:	e72f      	b.n	3418a6c4 <_dtoa_r+0x604>
3418a864:	1af2      	subs	r2, r6, r3
3418a866:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a868:	9d02      	ldr	r5, [sp, #8]
3418a86a:	4413      	add	r3, r2
3418a86c:	4652      	mov	r2, sl
3418a86e:	930a      	str	r3, [sp, #40]	@ 0x28
3418a870:	4633      	mov	r3, r6
3418a872:	2600      	movs	r6, #0
3418a874:	e726      	b.n	3418a6c4 <_dtoa_r+0x604>
3418a876:	9a02      	ldr	r2, [sp, #8]
3418a878:	eba2 050a 	sub.w	r5, r2, sl
3418a87c:	2200      	movs	r2, #0
3418a87e:	e721      	b.n	3418a6c4 <_dtoa_r+0x604>
3418a880:	461e      	mov	r6, r3
3418a882:	9d02      	ldr	r5, [sp, #8]
3418a884:	9c06      	ldr	r4, [sp, #24]
3418a886:	e72a      	b.n	3418a6de <_dtoa_r+0x61e>
3418a888:	9a01      	ldr	r2, [sp, #4]
3418a88a:	9203      	str	r2, [sp, #12]
3418a88c:	e752      	b.n	3418a734 <_dtoa_r+0x674>
3418a88e:	461a      	mov	r2, r3
3418a890:	9901      	ldr	r1, [sp, #4]
3418a892:	e751      	b.n	3418a738 <_dtoa_r+0x678>
3418a894:	9b03      	ldr	r3, [sp, #12]
3418a896:	9301      	str	r3, [sp, #4]
3418a898:	e752      	b.n	3418a740 <_dtoa_r+0x680>
3418a89a:	2300      	movs	r3, #0
3418a89c:	e77b      	b.n	3418a796 <_dtoa_r+0x6d6>
3418a89e:	9b08      	ldr	r3, [sp, #32]
3418a8a0:	e779      	b.n	3418a796 <_dtoa_r+0x6d6>
3418a8a2:	920b      	str	r2, [sp, #44]	@ 0x2c
3418a8a4:	e778      	b.n	3418a798 <_dtoa_r+0x6d8>
3418a8a6:	2300      	movs	r3, #0
3418a8a8:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a8aa:	e779      	b.n	3418a7a0 <_dtoa_r+0x6e0>
3418a8ac:	d093      	beq.n	3418a7d6 <_dtoa_r+0x716>
3418a8ae:	321c      	adds	r2, #28
3418a8b0:	9b02      	ldr	r3, [sp, #8]
3418a8b2:	4413      	add	r3, r2
3418a8b4:	4415      	add	r5, r2
3418a8b6:	9302      	str	r3, [sp, #8]
3418a8b8:	9b04      	ldr	r3, [sp, #16]
3418a8ba:	4413      	add	r3, r2
3418a8bc:	e78a      	b.n	3418a7d4 <_dtoa_r+0x714>
3418a8be:	4602      	mov	r2, r0
3418a8c0:	e7f5      	b.n	3418a8ae <_dtoa_r+0x7ee>
3418a8c2:	f1ba 0f00 	cmp.w	sl, #0
3418a8c6:	46d3      	mov	fp, sl
3418a8c8:	f8cd 800c 	str.w	r8, [sp, #12]
3418a8cc:	dc21      	bgt.n	3418a912 <_dtoa_r+0x852>
3418a8ce:	9b05      	ldr	r3, [sp, #20]
3418a8d0:	2b02      	cmp	r3, #2
3418a8d2:	dd1e      	ble.n	3418a912 <_dtoa_r+0x852>
3418a8d4:	f1bb 0f00 	cmp.w	fp, #0
3418a8d8:	f47f addf 	bne.w	3418a49a <_dtoa_r+0x3da>
3418a8dc:	4631      	mov	r1, r6
3418a8de:	465b      	mov	r3, fp
3418a8e0:	2205      	movs	r2, #5
3418a8e2:	4648      	mov	r0, r9
3418a8e4:	f000 fa96 	bl	3418ae14 <__multadd>
3418a8e8:	4601      	mov	r1, r0
3418a8ea:	4606      	mov	r6, r0
3418a8ec:	9801      	ldr	r0, [sp, #4]
3418a8ee:	f000 fcad 	bl	3418b24c <__mcmp>
3418a8f2:	2800      	cmp	r0, #0
3418a8f4:	f77f add1 	ble.w	3418a49a <_dtoa_r+0x3da>
3418a8f8:	2331      	movs	r3, #49	@ 0x31
3418a8fa:	463d      	mov	r5, r7
3418a8fc:	f805 3b01 	strb.w	r3, [r5], #1
3418a900:	9b03      	ldr	r3, [sp, #12]
3418a902:	3301      	adds	r3, #1
3418a904:	9303      	str	r3, [sp, #12]
3418a906:	e5cc      	b.n	3418a4a2 <_dtoa_r+0x3e2>
3418a908:	4656      	mov	r6, sl
3418a90a:	f8cd 800c 	str.w	r8, [sp, #12]
3418a90e:	4634      	mov	r4, r6
3418a910:	e7f2      	b.n	3418a8f8 <_dtoa_r+0x838>
3418a912:	9b06      	ldr	r3, [sp, #24]
3418a914:	2b00      	cmp	r3, #0
3418a916:	f000 8105 	beq.w	3418ab24 <_dtoa_r+0xa64>
3418a91a:	2d00      	cmp	r5, #0
3418a91c:	dd05      	ble.n	3418a92a <_dtoa_r+0x86a>
3418a91e:	4621      	mov	r1, r4
3418a920:	462a      	mov	r2, r5
3418a922:	4648      	mov	r0, r9
3418a924:	f000 fc26 	bl	3418b174 <__lshift>
3418a928:	4604      	mov	r4, r0
3418a92a:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418a92c:	2b00      	cmp	r3, #0
3418a92e:	d057      	beq.n	3418a9e0 <_dtoa_r+0x920>
3418a930:	6861      	ldr	r1, [r4, #4]
3418a932:	4648      	mov	r0, r9
3418a934:	f000 fa0e 	bl	3418ad54 <_Balloc>
3418a938:	4605      	mov	r5, r0
3418a93a:	b928      	cbnz	r0, 3418a948 <_dtoa_r+0x888>
3418a93c:	4b83      	ldr	r3, [pc, #524]	@ (3418ab4c <_dtoa_r+0xa8c>)
3418a93e:	4602      	mov	r2, r0
3418a940:	f240 21ef 	movw	r1, #751	@ 0x2ef
3418a944:	f7ff bbd5 	b.w	3418a0f2 <_dtoa_r+0x32>
3418a948:	6922      	ldr	r2, [r4, #16]
3418a94a:	f104 010c 	add.w	r1, r4, #12
3418a94e:	300c      	adds	r0, #12
3418a950:	3202      	adds	r2, #2
3418a952:	0092      	lsls	r2, r2, #2
3418a954:	f7ff fb19 	bl	34189f8a <memcpy>
3418a958:	2201      	movs	r2, #1
3418a95a:	4629      	mov	r1, r5
3418a95c:	4648      	mov	r0, r9
3418a95e:	f000 fc09 	bl	3418b174 <__lshift>
3418a962:	4680      	mov	r8, r0
3418a964:	1c7b      	adds	r3, r7, #1
3418a966:	9302      	str	r3, [sp, #8]
3418a968:	eb07 030b 	add.w	r3, r7, fp
3418a96c:	930a      	str	r3, [sp, #40]	@ 0x28
3418a96e:	9b08      	ldr	r3, [sp, #32]
3418a970:	f003 0301 	and.w	r3, r3, #1
3418a974:	9307      	str	r3, [sp, #28]
3418a976:	9b02      	ldr	r3, [sp, #8]
3418a978:	4631      	mov	r1, r6
3418a97a:	9801      	ldr	r0, [sp, #4]
3418a97c:	f103 3bff 	add.w	fp, r3, #4294967295	@ 0xffffffff
3418a980:	f7ff fb10 	bl	34189fa4 <quorem>
3418a984:	4621      	mov	r1, r4
3418a986:	9004      	str	r0, [sp, #16]
3418a988:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418a98c:	9801      	ldr	r0, [sp, #4]
3418a98e:	f000 fc5d 	bl	3418b24c <__mcmp>
3418a992:	4642      	mov	r2, r8
3418a994:	9006      	str	r0, [sp, #24]
3418a996:	4631      	mov	r1, r6
3418a998:	4648      	mov	r0, r9
3418a99a:	f000 fc73 	bl	3418b284 <__mdiff>
3418a99e:	68c2      	ldr	r2, [r0, #12]
3418a9a0:	4605      	mov	r5, r0
3418a9a2:	b9fa      	cbnz	r2, 3418a9e4 <_dtoa_r+0x924>
3418a9a4:	4601      	mov	r1, r0
3418a9a6:	9801      	ldr	r0, [sp, #4]
3418a9a8:	f000 fc50 	bl	3418b24c <__mcmp>
3418a9ac:	4602      	mov	r2, r0
3418a9ae:	4629      	mov	r1, r5
3418a9b0:	4648      	mov	r0, r9
3418a9b2:	9208      	str	r2, [sp, #32]
3418a9b4:	f000 fa0c 	bl	3418add0 <_Bfree>
3418a9b8:	9b05      	ldr	r3, [sp, #20]
3418a9ba:	9a08      	ldr	r2, [sp, #32]
3418a9bc:	9d02      	ldr	r5, [sp, #8]
3418a9be:	ea42 0103 	orr.w	r1, r2, r3
3418a9c2:	9b07      	ldr	r3, [sp, #28]
3418a9c4:	4319      	orrs	r1, r3
3418a9c6:	d10f      	bne.n	3418a9e8 <_dtoa_r+0x928>
3418a9c8:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418a9cc:	d028      	beq.n	3418aa20 <_dtoa_r+0x960>
3418a9ce:	9b06      	ldr	r3, [sp, #24]
3418a9d0:	2b00      	cmp	r3, #0
3418a9d2:	dd02      	ble.n	3418a9da <_dtoa_r+0x91a>
3418a9d4:	9b04      	ldr	r3, [sp, #16]
3418a9d6:	f103 0a31 	add.w	sl, r3, #49	@ 0x31
3418a9da:	f88b a000 	strb.w	sl, [fp]
3418a9de:	e562      	b.n	3418a4a6 <_dtoa_r+0x3e6>
3418a9e0:	46a0      	mov	r8, r4
3418a9e2:	e7bf      	b.n	3418a964 <_dtoa_r+0x8a4>
3418a9e4:	2201      	movs	r2, #1
3418a9e6:	e7e2      	b.n	3418a9ae <_dtoa_r+0x8ee>
3418a9e8:	9b06      	ldr	r3, [sp, #24]
3418a9ea:	2b00      	cmp	r3, #0
3418a9ec:	db04      	blt.n	3418a9f8 <_dtoa_r+0x938>
3418a9ee:	9905      	ldr	r1, [sp, #20]
3418a9f0:	430b      	orrs	r3, r1
3418a9f2:	9907      	ldr	r1, [sp, #28]
3418a9f4:	430b      	orrs	r3, r1
3418a9f6:	d120      	bne.n	3418aa3a <_dtoa_r+0x97a>
3418a9f8:	2a00      	cmp	r2, #0
3418a9fa:	ddee      	ble.n	3418a9da <_dtoa_r+0x91a>
3418a9fc:	2201      	movs	r2, #1
3418a9fe:	9901      	ldr	r1, [sp, #4]
3418aa00:	4648      	mov	r0, r9
3418aa02:	f000 fbb7 	bl	3418b174 <__lshift>
3418aa06:	4631      	mov	r1, r6
3418aa08:	9001      	str	r0, [sp, #4]
3418aa0a:	f000 fc1f 	bl	3418b24c <__mcmp>
3418aa0e:	2800      	cmp	r0, #0
3418aa10:	dc03      	bgt.n	3418aa1a <_dtoa_r+0x95a>
3418aa12:	d1e2      	bne.n	3418a9da <_dtoa_r+0x91a>
3418aa14:	f01a 0f01 	tst.w	sl, #1
3418aa18:	d0df      	beq.n	3418a9da <_dtoa_r+0x91a>
3418aa1a:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418aa1e:	d1d9      	bne.n	3418a9d4 <_dtoa_r+0x914>
3418aa20:	2339      	movs	r3, #57	@ 0x39
3418aa22:	f88b 3000 	strb.w	r3, [fp]
3418aa26:	462b      	mov	r3, r5
3418aa28:	461d      	mov	r5, r3
3418aa2a:	3b01      	subs	r3, #1
3418aa2c:	f815 2c01 	ldrb.w	r2, [r5, #-1]
3418aa30:	2a39      	cmp	r2, #57	@ 0x39
3418aa32:	d056      	beq.n	3418aae2 <_dtoa_r+0xa22>
3418aa34:	3201      	adds	r2, #1
3418aa36:	701a      	strb	r2, [r3, #0]
3418aa38:	e535      	b.n	3418a4a6 <_dtoa_r+0x3e6>
3418aa3a:	2a00      	cmp	r2, #0
3418aa3c:	dd07      	ble.n	3418aa4e <_dtoa_r+0x98e>
3418aa3e:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418aa42:	d0ed      	beq.n	3418aa20 <_dtoa_r+0x960>
3418aa44:	f10a 0301 	add.w	r3, sl, #1
3418aa48:	f88b 3000 	strb.w	r3, [fp]
3418aa4c:	e52b      	b.n	3418a4a6 <_dtoa_r+0x3e6>
3418aa4e:	9b02      	ldr	r3, [sp, #8]
3418aa50:	9a02      	ldr	r2, [sp, #8]
3418aa52:	f803 ac01 	strb.w	sl, [r3, #-1]
3418aa56:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418aa58:	4293      	cmp	r3, r2
3418aa5a:	d02c      	beq.n	3418aab6 <_dtoa_r+0x9f6>
3418aa5c:	2300      	movs	r3, #0
3418aa5e:	220a      	movs	r2, #10
3418aa60:	9901      	ldr	r1, [sp, #4]
3418aa62:	4648      	mov	r0, r9
3418aa64:	f000 f9d6 	bl	3418ae14 <__multadd>
3418aa68:	4544      	cmp	r4, r8
3418aa6a:	9001      	str	r0, [sp, #4]
3418aa6c:	f04f 0300 	mov.w	r3, #0
3418aa70:	f04f 020a 	mov.w	r2, #10
3418aa74:	4621      	mov	r1, r4
3418aa76:	4648      	mov	r0, r9
3418aa78:	d107      	bne.n	3418aa8a <_dtoa_r+0x9ca>
3418aa7a:	f000 f9cb 	bl	3418ae14 <__multadd>
3418aa7e:	4604      	mov	r4, r0
3418aa80:	4680      	mov	r8, r0
3418aa82:	9b02      	ldr	r3, [sp, #8]
3418aa84:	3301      	adds	r3, #1
3418aa86:	9302      	str	r3, [sp, #8]
3418aa88:	e775      	b.n	3418a976 <_dtoa_r+0x8b6>
3418aa8a:	f000 f9c3 	bl	3418ae14 <__multadd>
3418aa8e:	4641      	mov	r1, r8
3418aa90:	4604      	mov	r4, r0
3418aa92:	2300      	movs	r3, #0
3418aa94:	220a      	movs	r2, #10
3418aa96:	4648      	mov	r0, r9
3418aa98:	f000 f9bc 	bl	3418ae14 <__multadd>
3418aa9c:	4680      	mov	r8, r0
3418aa9e:	e7f0      	b.n	3418aa82 <_dtoa_r+0x9c2>
3418aaa0:	f1bb 0f00 	cmp.w	fp, #0
3418aaa4:	f10b 35ff 	add.w	r5, fp, #4294967295	@ 0xffffffff
3418aaa8:	f107 0201 	add.w	r2, r7, #1
3418aaac:	46a0      	mov	r8, r4
3418aaae:	bfd8      	it	le
3418aab0:	2500      	movle	r5, #0
3418aab2:	2400      	movs	r4, #0
3418aab4:	4415      	add	r5, r2
3418aab6:	2201      	movs	r2, #1
3418aab8:	9901      	ldr	r1, [sp, #4]
3418aaba:	4648      	mov	r0, r9
3418aabc:	f000 fb5a 	bl	3418b174 <__lshift>
3418aac0:	4631      	mov	r1, r6
3418aac2:	9001      	str	r0, [sp, #4]
3418aac4:	f000 fbc2 	bl	3418b24c <__mcmp>
3418aac8:	2800      	cmp	r0, #0
3418aaca:	dcac      	bgt.n	3418aa26 <_dtoa_r+0x966>
3418aacc:	d102      	bne.n	3418aad4 <_dtoa_r+0xa14>
3418aace:	f01a 0f01 	tst.w	sl, #1
3418aad2:	d1a8      	bne.n	3418aa26 <_dtoa_r+0x966>
3418aad4:	462b      	mov	r3, r5
3418aad6:	461d      	mov	r5, r3
3418aad8:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418aadc:	2a30      	cmp	r2, #48	@ 0x30
3418aade:	d0fa      	beq.n	3418aad6 <_dtoa_r+0xa16>
3418aae0:	e4e1      	b.n	3418a4a6 <_dtoa_r+0x3e6>
3418aae2:	429f      	cmp	r7, r3
3418aae4:	d1a0      	bne.n	3418aa28 <_dtoa_r+0x968>
3418aae6:	9b03      	ldr	r3, [sp, #12]
3418aae8:	3301      	adds	r3, #1
3418aaea:	9303      	str	r3, [sp, #12]
3418aaec:	2331      	movs	r3, #49	@ 0x31
3418aaee:	703b      	strb	r3, [r7, #0]
3418aaf0:	e4d9      	b.n	3418a4a6 <_dtoa_r+0x3e6>
3418aaf2:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418aaf4:	4f16      	ldr	r7, [pc, #88]	@ (3418ab50 <_dtoa_r+0xa90>)
3418aaf6:	b11b      	cbz	r3, 3418ab00 <_dtoa_r+0xa40>
3418aaf8:	f107 0308 	add.w	r3, r7, #8
3418aafc:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418aafe:	6013      	str	r3, [r2, #0]
3418ab00:	4638      	mov	r0, r7
3418ab02:	b011      	add	sp, #68	@ 0x44
3418ab04:	ecbd 8b02 	vpop	{d8}
3418ab08:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418ab0c:	9b05      	ldr	r3, [sp, #20]
3418ab0e:	2b01      	cmp	r3, #1
3418ab10:	f77f ae29 	ble.w	3418a766 <_dtoa_r+0x6a6>
3418ab14:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418ab16:	930b      	str	r3, [sp, #44]	@ 0x2c
3418ab18:	2001      	movs	r0, #1
3418ab1a:	e649      	b.n	3418a7b0 <_dtoa_r+0x6f0>
3418ab1c:	f1bb 0f00 	cmp.w	fp, #0
3418ab20:	f77f aed5 	ble.w	3418a8ce <_dtoa_r+0x80e>
3418ab24:	463d      	mov	r5, r7
3418ab26:	4631      	mov	r1, r6
3418ab28:	9801      	ldr	r0, [sp, #4]
3418ab2a:	f7ff fa3b 	bl	34189fa4 <quorem>
3418ab2e:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418ab32:	f805 ab01 	strb.w	sl, [r5], #1
3418ab36:	1bea      	subs	r2, r5, r7
3418ab38:	4593      	cmp	fp, r2
3418ab3a:	ddb1      	ble.n	3418aaa0 <_dtoa_r+0x9e0>
3418ab3c:	2300      	movs	r3, #0
3418ab3e:	220a      	movs	r2, #10
3418ab40:	9901      	ldr	r1, [sp, #4]
3418ab42:	4648      	mov	r0, r9
3418ab44:	f000 f966 	bl	3418ae14 <__multadd>
3418ab48:	9001      	str	r0, [sp, #4]
3418ab4a:	e7ec      	b.n	3418ab26 <_dtoa_r+0xa66>
3418ab4c:	3418bd62 	.word	0x3418bd62
3418ab50:	3418bce6 	.word	0x3418bce6

3418ab54 <_free_r>:
3418ab54:	b538      	push	{r3, r4, r5, lr}
3418ab56:	4605      	mov	r5, r0
3418ab58:	2900      	cmp	r1, #0
3418ab5a:	d041      	beq.n	3418abe0 <_free_r+0x8c>
3418ab5c:	f851 3c04 	ldr.w	r3, [r1, #-4]
3418ab60:	1f0c      	subs	r4, r1, #4
3418ab62:	2b00      	cmp	r3, #0
3418ab64:	bfb8      	it	lt
3418ab66:	18e4      	addlt	r4, r4, r3
3418ab68:	f000 f8e8 	bl	3418ad3c <__malloc_lock>
3418ab6c:	4a1d      	ldr	r2, [pc, #116]	@ (3418abe4 <_free_r+0x90>)
3418ab6e:	6813      	ldr	r3, [r2, #0]
3418ab70:	b933      	cbnz	r3, 3418ab80 <_free_r+0x2c>
3418ab72:	6063      	str	r3, [r4, #4]
3418ab74:	6014      	str	r4, [r2, #0]
3418ab76:	4628      	mov	r0, r5
3418ab78:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418ab7c:	f000 b8e4 	b.w	3418ad48 <__malloc_unlock>
3418ab80:	42a3      	cmp	r3, r4
3418ab82:	d908      	bls.n	3418ab96 <_free_r+0x42>
3418ab84:	6820      	ldr	r0, [r4, #0]
3418ab86:	1821      	adds	r1, r4, r0
3418ab88:	428b      	cmp	r3, r1
3418ab8a:	bf01      	itttt	eq
3418ab8c:	6819      	ldreq	r1, [r3, #0]
3418ab8e:	685b      	ldreq	r3, [r3, #4]
3418ab90:	1809      	addeq	r1, r1, r0
3418ab92:	6021      	streq	r1, [r4, #0]
3418ab94:	e7ed      	b.n	3418ab72 <_free_r+0x1e>
3418ab96:	461a      	mov	r2, r3
3418ab98:	685b      	ldr	r3, [r3, #4]
3418ab9a:	b10b      	cbz	r3, 3418aba0 <_free_r+0x4c>
3418ab9c:	42a3      	cmp	r3, r4
3418ab9e:	d9fa      	bls.n	3418ab96 <_free_r+0x42>
3418aba0:	6811      	ldr	r1, [r2, #0]
3418aba2:	1850      	adds	r0, r2, r1
3418aba4:	42a0      	cmp	r0, r4
3418aba6:	d10b      	bne.n	3418abc0 <_free_r+0x6c>
3418aba8:	6820      	ldr	r0, [r4, #0]
3418abaa:	4401      	add	r1, r0
3418abac:	1850      	adds	r0, r2, r1
3418abae:	6011      	str	r1, [r2, #0]
3418abb0:	4283      	cmp	r3, r0
3418abb2:	d1e0      	bne.n	3418ab76 <_free_r+0x22>
3418abb4:	6818      	ldr	r0, [r3, #0]
3418abb6:	685b      	ldr	r3, [r3, #4]
3418abb8:	4408      	add	r0, r1
3418abba:	6053      	str	r3, [r2, #4]
3418abbc:	6010      	str	r0, [r2, #0]
3418abbe:	e7da      	b.n	3418ab76 <_free_r+0x22>
3418abc0:	d902      	bls.n	3418abc8 <_free_r+0x74>
3418abc2:	230c      	movs	r3, #12
3418abc4:	602b      	str	r3, [r5, #0]
3418abc6:	e7d6      	b.n	3418ab76 <_free_r+0x22>
3418abc8:	6820      	ldr	r0, [r4, #0]
3418abca:	1821      	adds	r1, r4, r0
3418abcc:	428b      	cmp	r3, r1
3418abce:	bf02      	ittt	eq
3418abd0:	6819      	ldreq	r1, [r3, #0]
3418abd2:	685b      	ldreq	r3, [r3, #4]
3418abd4:	1809      	addeq	r1, r1, r0
3418abd6:	6063      	str	r3, [r4, #4]
3418abd8:	bf08      	it	eq
3418abda:	6021      	streq	r1, [r4, #0]
3418abdc:	6054      	str	r4, [r2, #4]
3418abde:	e7ca      	b.n	3418ab76 <_free_r+0x22>
3418abe0:	bd38      	pop	{r3, r4, r5, pc}
3418abe2:	bf00      	nop
3418abe4:	341d42fc 	.word	0x341d42fc

3418abe8 <malloc>:
3418abe8:	4b02      	ldr	r3, [pc, #8]	@ (3418abf4 <malloc+0xc>)
3418abea:	4601      	mov	r1, r0
3418abec:	6818      	ldr	r0, [r3, #0]
3418abee:	f000 b825 	b.w	3418ac3c <_malloc_r>
3418abf2:	bf00      	nop
3418abf4:	341c7818 	.word	0x341c7818

3418abf8 <sbrk_aligned>:
3418abf8:	b570      	push	{r4, r5, r6, lr}
3418abfa:	4e0f      	ldr	r6, [pc, #60]	@ (3418ac38 <sbrk_aligned+0x40>)
3418abfc:	460c      	mov	r4, r1
3418abfe:	4605      	mov	r5, r0
3418ac00:	6831      	ldr	r1, [r6, #0]
3418ac02:	b911      	cbnz	r1, 3418ac0a <sbrk_aligned+0x12>
3418ac04:	f000 fe98 	bl	3418b938 <_sbrk_r>
3418ac08:	6030      	str	r0, [r6, #0]
3418ac0a:	4621      	mov	r1, r4
3418ac0c:	4628      	mov	r0, r5
3418ac0e:	f000 fe93 	bl	3418b938 <_sbrk_r>
3418ac12:	1c43      	adds	r3, r0, #1
3418ac14:	d103      	bne.n	3418ac1e <sbrk_aligned+0x26>
3418ac16:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
3418ac1a:	4620      	mov	r0, r4
3418ac1c:	bd70      	pop	{r4, r5, r6, pc}
3418ac1e:	1cc4      	adds	r4, r0, #3
3418ac20:	f024 0403 	bic.w	r4, r4, #3
3418ac24:	42a0      	cmp	r0, r4
3418ac26:	d0f8      	beq.n	3418ac1a <sbrk_aligned+0x22>
3418ac28:	1a21      	subs	r1, r4, r0
3418ac2a:	4628      	mov	r0, r5
3418ac2c:	f000 fe84 	bl	3418b938 <_sbrk_r>
3418ac30:	3001      	adds	r0, #1
3418ac32:	d1f2      	bne.n	3418ac1a <sbrk_aligned+0x22>
3418ac34:	e7ef      	b.n	3418ac16 <sbrk_aligned+0x1e>
3418ac36:	bf00      	nop
3418ac38:	341d42f8 	.word	0x341d42f8

3418ac3c <_malloc_r>:
3418ac3c:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418ac40:	1ccd      	adds	r5, r1, #3
3418ac42:	4606      	mov	r6, r0
3418ac44:	f025 0503 	bic.w	r5, r5, #3
3418ac48:	3508      	adds	r5, #8
3418ac4a:	2d0c      	cmp	r5, #12
3418ac4c:	bf38      	it	cc
3418ac4e:	250c      	movcc	r5, #12
3418ac50:	2d00      	cmp	r5, #0
3418ac52:	db01      	blt.n	3418ac58 <_malloc_r+0x1c>
3418ac54:	42a9      	cmp	r1, r5
3418ac56:	d904      	bls.n	3418ac62 <_malloc_r+0x26>
3418ac58:	230c      	movs	r3, #12
3418ac5a:	6033      	str	r3, [r6, #0]
3418ac5c:	2000      	movs	r0, #0
3418ac5e:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418ac62:	f8df 80d4 	ldr.w	r8, [pc, #212]	@ 3418ad38 <_malloc_r+0xfc>
3418ac66:	f000 f869 	bl	3418ad3c <__malloc_lock>
3418ac6a:	f8d8 3000 	ldr.w	r3, [r8]
3418ac6e:	461c      	mov	r4, r3
3418ac70:	bb44      	cbnz	r4, 3418acc4 <_malloc_r+0x88>
3418ac72:	4629      	mov	r1, r5
3418ac74:	4630      	mov	r0, r6
3418ac76:	f7ff ffbf 	bl	3418abf8 <sbrk_aligned>
3418ac7a:	1c43      	adds	r3, r0, #1
3418ac7c:	4604      	mov	r4, r0
3418ac7e:	d158      	bne.n	3418ad32 <_malloc_r+0xf6>
3418ac80:	f8d8 4000 	ldr.w	r4, [r8]
3418ac84:	4627      	mov	r7, r4
3418ac86:	2f00      	cmp	r7, #0
3418ac88:	d143      	bne.n	3418ad12 <_malloc_r+0xd6>
3418ac8a:	2c00      	cmp	r4, #0
3418ac8c:	d04b      	beq.n	3418ad26 <_malloc_r+0xea>
3418ac8e:	6823      	ldr	r3, [r4, #0]
3418ac90:	4639      	mov	r1, r7
3418ac92:	4630      	mov	r0, r6
3418ac94:	eb04 0903 	add.w	r9, r4, r3
3418ac98:	f000 fe4e 	bl	3418b938 <_sbrk_r>
3418ac9c:	4581      	cmp	r9, r0
3418ac9e:	d142      	bne.n	3418ad26 <_malloc_r+0xea>
3418aca0:	6821      	ldr	r1, [r4, #0]
3418aca2:	4630      	mov	r0, r6
3418aca4:	1a6d      	subs	r5, r5, r1
3418aca6:	4629      	mov	r1, r5
3418aca8:	f7ff ffa6 	bl	3418abf8 <sbrk_aligned>
3418acac:	3001      	adds	r0, #1
3418acae:	d03a      	beq.n	3418ad26 <_malloc_r+0xea>
3418acb0:	6823      	ldr	r3, [r4, #0]
3418acb2:	442b      	add	r3, r5
3418acb4:	6023      	str	r3, [r4, #0]
3418acb6:	f8d8 3000 	ldr.w	r3, [r8]
3418acba:	685a      	ldr	r2, [r3, #4]
3418acbc:	bb62      	cbnz	r2, 3418ad18 <_malloc_r+0xdc>
3418acbe:	f8c8 7000 	str.w	r7, [r8]
3418acc2:	e00f      	b.n	3418ace4 <_malloc_r+0xa8>
3418acc4:	6822      	ldr	r2, [r4, #0]
3418acc6:	1b52      	subs	r2, r2, r5
3418acc8:	d420      	bmi.n	3418ad0c <_malloc_r+0xd0>
3418acca:	2a0b      	cmp	r2, #11
3418accc:	d917      	bls.n	3418acfe <_malloc_r+0xc2>
3418acce:	1961      	adds	r1, r4, r5
3418acd0:	42a3      	cmp	r3, r4
3418acd2:	6025      	str	r5, [r4, #0]
3418acd4:	bf18      	it	ne
3418acd6:	6059      	strne	r1, [r3, #4]
3418acd8:	6863      	ldr	r3, [r4, #4]
3418acda:	bf08      	it	eq
3418acdc:	f8c8 1000 	streq.w	r1, [r8]
3418ace0:	5162      	str	r2, [r4, r5]
3418ace2:	604b      	str	r3, [r1, #4]
3418ace4:	4630      	mov	r0, r6
3418ace6:	f000 f82f 	bl	3418ad48 <__malloc_unlock>
3418acea:	f104 000b 	add.w	r0, r4, #11
3418acee:	1d23      	adds	r3, r4, #4
3418acf0:	f020 0007 	bic.w	r0, r0, #7
3418acf4:	1ac2      	subs	r2, r0, r3
3418acf6:	bf1c      	itt	ne
3418acf8:	1a1b      	subne	r3, r3, r0
3418acfa:	50a3      	strne	r3, [r4, r2]
3418acfc:	e7af      	b.n	3418ac5e <_malloc_r+0x22>
3418acfe:	6862      	ldr	r2, [r4, #4]
3418ad00:	42a3      	cmp	r3, r4
3418ad02:	bf0c      	ite	eq
3418ad04:	f8c8 2000 	streq.w	r2, [r8]
3418ad08:	605a      	strne	r2, [r3, #4]
3418ad0a:	e7eb      	b.n	3418ace4 <_malloc_r+0xa8>
3418ad0c:	4623      	mov	r3, r4
3418ad0e:	6864      	ldr	r4, [r4, #4]
3418ad10:	e7ae      	b.n	3418ac70 <_malloc_r+0x34>
3418ad12:	463c      	mov	r4, r7
3418ad14:	687f      	ldr	r7, [r7, #4]
3418ad16:	e7b6      	b.n	3418ac86 <_malloc_r+0x4a>
3418ad18:	461a      	mov	r2, r3
3418ad1a:	685b      	ldr	r3, [r3, #4]
3418ad1c:	42a3      	cmp	r3, r4
3418ad1e:	d1fb      	bne.n	3418ad18 <_malloc_r+0xdc>
3418ad20:	2300      	movs	r3, #0
3418ad22:	6053      	str	r3, [r2, #4]
3418ad24:	e7de      	b.n	3418ace4 <_malloc_r+0xa8>
3418ad26:	230c      	movs	r3, #12
3418ad28:	4630      	mov	r0, r6
3418ad2a:	6033      	str	r3, [r6, #0]
3418ad2c:	f000 f80c 	bl	3418ad48 <__malloc_unlock>
3418ad30:	e794      	b.n	3418ac5c <_malloc_r+0x20>
3418ad32:	6005      	str	r5, [r0, #0]
3418ad34:	e7d6      	b.n	3418ace4 <_malloc_r+0xa8>
3418ad36:	bf00      	nop
3418ad38:	341d42fc 	.word	0x341d42fc

3418ad3c <__malloc_lock>:
3418ad3c:	4801      	ldr	r0, [pc, #4]	@ (3418ad44 <__malloc_lock+0x8>)
3418ad3e:	f7ff b914 	b.w	34189f6a <__retarget_lock_acquire_recursive>
3418ad42:	bf00      	nop
3418ad44:	341d42f4 	.word	0x341d42f4

3418ad48 <__malloc_unlock>:
3418ad48:	4801      	ldr	r0, [pc, #4]	@ (3418ad50 <__malloc_unlock+0x8>)
3418ad4a:	f7ff b90f 	b.w	34189f6c <__retarget_lock_release_recursive>
3418ad4e:	bf00      	nop
3418ad50:	341d42f4 	.word	0x341d42f4

3418ad54 <_Balloc>:
3418ad54:	b570      	push	{r4, r5, r6, lr}
3418ad56:	69c4      	ldr	r4, [r0, #28]
3418ad58:	4605      	mov	r5, r0
3418ad5a:	460e      	mov	r6, r1
3418ad5c:	b984      	cbnz	r4, 3418ad80 <_Balloc+0x2c>
3418ad5e:	2010      	movs	r0, #16
3418ad60:	f7ff ff42 	bl	3418abe8 <malloc>
3418ad64:	4604      	mov	r4, r0
3418ad66:	61e8      	str	r0, [r5, #28]
3418ad68:	b928      	cbnz	r0, 3418ad76 <_Balloc+0x22>
3418ad6a:	4602      	mov	r2, r0
3418ad6c:	4b16      	ldr	r3, [pc, #88]	@ (3418adc8 <_Balloc+0x74>)
3418ad6e:	216b      	movs	r1, #107	@ 0x6b
3418ad70:	4816      	ldr	r0, [pc, #88]	@ (3418adcc <_Balloc+0x78>)
3418ad72:	f000 fdf1 	bl	3418b958 <__assert_func>
3418ad76:	2300      	movs	r3, #0
3418ad78:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418ad7c:	6003      	str	r3, [r0, #0]
3418ad7e:	60c3      	str	r3, [r0, #12]
3418ad80:	68e3      	ldr	r3, [r4, #12]
3418ad82:	b953      	cbnz	r3, 3418ad9a <_Balloc+0x46>
3418ad84:	2221      	movs	r2, #33	@ 0x21
3418ad86:	2104      	movs	r1, #4
3418ad88:	4628      	mov	r0, r5
3418ad8a:	f000 fe03 	bl	3418b994 <_calloc_r>
3418ad8e:	69eb      	ldr	r3, [r5, #28]
3418ad90:	60e0      	str	r0, [r4, #12]
3418ad92:	68db      	ldr	r3, [r3, #12]
3418ad94:	b90b      	cbnz	r3, 3418ad9a <_Balloc+0x46>
3418ad96:	2000      	movs	r0, #0
3418ad98:	bd70      	pop	{r4, r5, r6, pc}
3418ad9a:	f853 0026 	ldr.w	r0, [r3, r6, lsl #2]
3418ad9e:	b130      	cbz	r0, 3418adae <_Balloc+0x5a>
3418ada0:	6802      	ldr	r2, [r0, #0]
3418ada2:	f843 2026 	str.w	r2, [r3, r6, lsl #2]
3418ada6:	2300      	movs	r3, #0
3418ada8:	e9c0 3303 	strd	r3, r3, [r0, #12]
3418adac:	e7f4      	b.n	3418ad98 <_Balloc+0x44>
3418adae:	2101      	movs	r1, #1
3418adb0:	4628      	mov	r0, r5
3418adb2:	fa01 f406 	lsl.w	r4, r1, r6
3418adb6:	1d62      	adds	r2, r4, #5
3418adb8:	0092      	lsls	r2, r2, #2
3418adba:	f000 fdeb 	bl	3418b994 <_calloc_r>
3418adbe:	2800      	cmp	r0, #0
3418adc0:	d0e9      	beq.n	3418ad96 <_Balloc+0x42>
3418adc2:	e9c0 6401 	strd	r6, r4, [r0, #4]
3418adc6:	e7ee      	b.n	3418ada6 <_Balloc+0x52>
3418adc8:	3418bcf3 	.word	0x3418bcf3
3418adcc:	3418bd73 	.word	0x3418bd73

3418add0 <_Bfree>:
3418add0:	b570      	push	{r4, r5, r6, lr}
3418add2:	69c6      	ldr	r6, [r0, #28]
3418add4:	4605      	mov	r5, r0
3418add6:	460c      	mov	r4, r1
3418add8:	b976      	cbnz	r6, 3418adf8 <_Bfree+0x28>
3418adda:	2010      	movs	r0, #16
3418addc:	f7ff ff04 	bl	3418abe8 <malloc>
3418ade0:	4602      	mov	r2, r0
3418ade2:	61e8      	str	r0, [r5, #28]
3418ade4:	b920      	cbnz	r0, 3418adf0 <_Bfree+0x20>
3418ade6:	4b09      	ldr	r3, [pc, #36]	@ (3418ae0c <_Bfree+0x3c>)
3418ade8:	218f      	movs	r1, #143	@ 0x8f
3418adea:	4809      	ldr	r0, [pc, #36]	@ (3418ae10 <_Bfree+0x40>)
3418adec:	f000 fdb4 	bl	3418b958 <__assert_func>
3418adf0:	e9c0 6601 	strd	r6, r6, [r0, #4]
3418adf4:	6006      	str	r6, [r0, #0]
3418adf6:	60c6      	str	r6, [r0, #12]
3418adf8:	b13c      	cbz	r4, 3418ae0a <_Bfree+0x3a>
3418adfa:	69eb      	ldr	r3, [r5, #28]
3418adfc:	6862      	ldr	r2, [r4, #4]
3418adfe:	68db      	ldr	r3, [r3, #12]
3418ae00:	f853 1022 	ldr.w	r1, [r3, r2, lsl #2]
3418ae04:	6021      	str	r1, [r4, #0]
3418ae06:	f843 4022 	str.w	r4, [r3, r2, lsl #2]
3418ae0a:	bd70      	pop	{r4, r5, r6, pc}
3418ae0c:	3418bcf3 	.word	0x3418bcf3
3418ae10:	3418bd73 	.word	0x3418bd73

3418ae14 <__multadd>:
3418ae14:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418ae18:	f101 0c14 	add.w	ip, r1, #20
3418ae1c:	4607      	mov	r7, r0
3418ae1e:	460c      	mov	r4, r1
3418ae20:	461e      	mov	r6, r3
3418ae22:	690d      	ldr	r5, [r1, #16]
3418ae24:	2000      	movs	r0, #0
3418ae26:	f8dc 3000 	ldr.w	r3, [ip]
3418ae2a:	3001      	adds	r0, #1
3418ae2c:	b299      	uxth	r1, r3
3418ae2e:	4285      	cmp	r5, r0
3418ae30:	fb02 6101 	mla	r1, r2, r1, r6
3418ae34:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418ae38:	ea4f 4311 	mov.w	r3, r1, lsr #16
3418ae3c:	b289      	uxth	r1, r1
3418ae3e:	fb02 3306 	mla	r3, r2, r6, r3
3418ae42:	eb01 4103 	add.w	r1, r1, r3, lsl #16
3418ae46:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418ae4a:	f84c 1b04 	str.w	r1, [ip], #4
3418ae4e:	dcea      	bgt.n	3418ae26 <__multadd+0x12>
3418ae50:	b30e      	cbz	r6, 3418ae96 <__multadd+0x82>
3418ae52:	68a3      	ldr	r3, [r4, #8]
3418ae54:	42ab      	cmp	r3, r5
3418ae56:	dc19      	bgt.n	3418ae8c <__multadd+0x78>
3418ae58:	6861      	ldr	r1, [r4, #4]
3418ae5a:	4638      	mov	r0, r7
3418ae5c:	3101      	adds	r1, #1
3418ae5e:	f7ff ff79 	bl	3418ad54 <_Balloc>
3418ae62:	4680      	mov	r8, r0
3418ae64:	b928      	cbnz	r0, 3418ae72 <__multadd+0x5e>
3418ae66:	4602      	mov	r2, r0
3418ae68:	4b0c      	ldr	r3, [pc, #48]	@ (3418ae9c <__multadd+0x88>)
3418ae6a:	21ba      	movs	r1, #186	@ 0xba
3418ae6c:	480c      	ldr	r0, [pc, #48]	@ (3418aea0 <__multadd+0x8c>)
3418ae6e:	f000 fd73 	bl	3418b958 <__assert_func>
3418ae72:	6922      	ldr	r2, [r4, #16]
3418ae74:	f104 010c 	add.w	r1, r4, #12
3418ae78:	300c      	adds	r0, #12
3418ae7a:	3202      	adds	r2, #2
3418ae7c:	0092      	lsls	r2, r2, #2
3418ae7e:	f7ff f884 	bl	34189f8a <memcpy>
3418ae82:	4621      	mov	r1, r4
3418ae84:	4644      	mov	r4, r8
3418ae86:	4638      	mov	r0, r7
3418ae88:	f7ff ffa2 	bl	3418add0 <_Bfree>
3418ae8c:	eb04 0385 	add.w	r3, r4, r5, lsl #2
3418ae90:	3501      	adds	r5, #1
3418ae92:	615e      	str	r6, [r3, #20]
3418ae94:	6125      	str	r5, [r4, #16]
3418ae96:	4620      	mov	r0, r4
3418ae98:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418ae9c:	3418bd62 	.word	0x3418bd62
3418aea0:	3418bd73 	.word	0x3418bd73

3418aea4 <__hi0bits>:
3418aea4:	f5b0 3f80 	cmp.w	r0, #65536	@ 0x10000
3418aea8:	4603      	mov	r3, r0
3418aeaa:	bf36      	itet	cc
3418aeac:	0403      	lslcc	r3, r0, #16
3418aeae:	2000      	movcs	r0, #0
3418aeb0:	2010      	movcc	r0, #16
3418aeb2:	f1b3 7f80 	cmp.w	r3, #16777216	@ 0x1000000
3418aeb6:	bf3c      	itt	cc
3418aeb8:	021b      	lslcc	r3, r3, #8
3418aeba:	3008      	addcc	r0, #8
3418aebc:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418aec0:	bf3c      	itt	cc
3418aec2:	011b      	lslcc	r3, r3, #4
3418aec4:	3004      	addcc	r0, #4
3418aec6:	f1b3 4f80 	cmp.w	r3, #1073741824	@ 0x40000000
3418aeca:	bf3c      	itt	cc
3418aecc:	009b      	lslcc	r3, r3, #2
3418aece:	3002      	addcc	r0, #2
3418aed0:	2b00      	cmp	r3, #0
3418aed2:	db05      	blt.n	3418aee0 <__hi0bits+0x3c>
3418aed4:	f013 4f80 	tst.w	r3, #1073741824	@ 0x40000000
3418aed8:	f100 0001 	add.w	r0, r0, #1
3418aedc:	bf08      	it	eq
3418aede:	2020      	moveq	r0, #32
3418aee0:	4770      	bx	lr

3418aee2 <__lo0bits>:
3418aee2:	6803      	ldr	r3, [r0, #0]
3418aee4:	4602      	mov	r2, r0
3418aee6:	f013 0007 	ands.w	r0, r3, #7
3418aeea:	d00b      	beq.n	3418af04 <__lo0bits+0x22>
3418aeec:	07d9      	lsls	r1, r3, #31
3418aeee:	d421      	bmi.n	3418af34 <__lo0bits+0x52>
3418aef0:	0798      	lsls	r0, r3, #30
3418aef2:	bf47      	ittee	mi
3418aef4:	085b      	lsrmi	r3, r3, #1
3418aef6:	2001      	movmi	r0, #1
3418aef8:	089b      	lsrpl	r3, r3, #2
3418aefa:	2002      	movpl	r0, #2
3418aefc:	bf4c      	ite	mi
3418aefe:	6013      	strmi	r3, [r2, #0]
3418af00:	6013      	strpl	r3, [r2, #0]
3418af02:	4770      	bx	lr
3418af04:	b299      	uxth	r1, r3
3418af06:	b909      	cbnz	r1, 3418af0c <__lo0bits+0x2a>
3418af08:	0c1b      	lsrs	r3, r3, #16
3418af0a:	2010      	movs	r0, #16
3418af0c:	b2d9      	uxtb	r1, r3
3418af0e:	b909      	cbnz	r1, 3418af14 <__lo0bits+0x32>
3418af10:	3008      	adds	r0, #8
3418af12:	0a1b      	lsrs	r3, r3, #8
3418af14:	0719      	lsls	r1, r3, #28
3418af16:	bf04      	itt	eq
3418af18:	091b      	lsreq	r3, r3, #4
3418af1a:	3004      	addeq	r0, #4
3418af1c:	0799      	lsls	r1, r3, #30
3418af1e:	bf04      	itt	eq
3418af20:	089b      	lsreq	r3, r3, #2
3418af22:	3002      	addeq	r0, #2
3418af24:	07d9      	lsls	r1, r3, #31
3418af26:	d403      	bmi.n	3418af30 <__lo0bits+0x4e>
3418af28:	085b      	lsrs	r3, r3, #1
3418af2a:	f100 0001 	add.w	r0, r0, #1
3418af2e:	d003      	beq.n	3418af38 <__lo0bits+0x56>
3418af30:	6013      	str	r3, [r2, #0]
3418af32:	4770      	bx	lr
3418af34:	2000      	movs	r0, #0
3418af36:	4770      	bx	lr
3418af38:	2020      	movs	r0, #32
3418af3a:	4770      	bx	lr

3418af3c <__i2b>:
3418af3c:	b510      	push	{r4, lr}
3418af3e:	460c      	mov	r4, r1
3418af40:	2101      	movs	r1, #1
3418af42:	f7ff ff07 	bl	3418ad54 <_Balloc>
3418af46:	4602      	mov	r2, r0
3418af48:	b928      	cbnz	r0, 3418af56 <__i2b+0x1a>
3418af4a:	4b05      	ldr	r3, [pc, #20]	@ (3418af60 <__i2b+0x24>)
3418af4c:	f240 1145 	movw	r1, #325	@ 0x145
3418af50:	4804      	ldr	r0, [pc, #16]	@ (3418af64 <__i2b+0x28>)
3418af52:	f000 fd01 	bl	3418b958 <__assert_func>
3418af56:	2301      	movs	r3, #1
3418af58:	6144      	str	r4, [r0, #20]
3418af5a:	6103      	str	r3, [r0, #16]
3418af5c:	bd10      	pop	{r4, pc}
3418af5e:	bf00      	nop
3418af60:	3418bd62 	.word	0x3418bd62
3418af64:	3418bd73 	.word	0x3418bd73

3418af68 <__multiply>:
3418af68:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418af6c:	f8d1 9010 	ldr.w	r9, [r1, #16]
3418af70:	b085      	sub	sp, #20
3418af72:	f8d2 a010 	ldr.w	sl, [r2, #16]
3418af76:	4688      	mov	r8, r1
3418af78:	4614      	mov	r4, r2
3418af7a:	45d1      	cmp	r9, sl
3418af7c:	db04      	blt.n	3418af88 <__multiply+0x20>
3418af7e:	4653      	mov	r3, sl
3418af80:	460c      	mov	r4, r1
3418af82:	46ca      	mov	sl, r9
3418af84:	4690      	mov	r8, r2
3418af86:	4699      	mov	r9, r3
3418af88:	eb0a 0609 	add.w	r6, sl, r9
3418af8c:	68a3      	ldr	r3, [r4, #8]
3418af8e:	6861      	ldr	r1, [r4, #4]
3418af90:	42b3      	cmp	r3, r6
3418af92:	bfb8      	it	lt
3418af94:	3101      	addlt	r1, #1
3418af96:	f7ff fedd 	bl	3418ad54 <_Balloc>
3418af9a:	b930      	cbnz	r0, 3418afaa <__multiply+0x42>
3418af9c:	4602      	mov	r2, r0
3418af9e:	4b45      	ldr	r3, [pc, #276]	@ (3418b0b4 <__multiply+0x14c>)
3418afa0:	f44f 71b1 	mov.w	r1, #354	@ 0x162
3418afa4:	4844      	ldr	r0, [pc, #272]	@ (3418b0b8 <__multiply+0x150>)
3418afa6:	f000 fcd7 	bl	3418b958 <__assert_func>
3418afaa:	f100 0514 	add.w	r5, r0, #20
3418afae:	2200      	movs	r2, #0
3418afb0:	eb05 0786 	add.w	r7, r5, r6, lsl #2
3418afb4:	462b      	mov	r3, r5
3418afb6:	42bb      	cmp	r3, r7
3418afb8:	d31f      	bcc.n	3418affa <__multiply+0x92>
3418afba:	f104 0c14 	add.w	ip, r4, #20
3418afbe:	f108 0114 	add.w	r1, r8, #20
3418afc2:	eb0c 038a 	add.w	r3, ip, sl, lsl #2
3418afc6:	eb01 0289 	add.w	r2, r1, r9, lsl #2
3418afca:	9202      	str	r2, [sp, #8]
3418afcc:	1b1a      	subs	r2, r3, r4
3418afce:	3415      	adds	r4, #21
3418afd0:	3a15      	subs	r2, #21
3418afd2:	f022 0203 	bic.w	r2, r2, #3
3418afd6:	429c      	cmp	r4, r3
3418afd8:	bf88      	it	hi
3418afda:	2200      	movhi	r2, #0
3418afdc:	9201      	str	r2, [sp, #4]
3418afde:	9a02      	ldr	r2, [sp, #8]
3418afe0:	9103      	str	r1, [sp, #12]
3418afe2:	428a      	cmp	r2, r1
3418afe4:	d80c      	bhi.n	3418b000 <__multiply+0x98>
3418afe6:	2e00      	cmp	r6, #0
3418afe8:	dd03      	ble.n	3418aff2 <__multiply+0x8a>
3418afea:	f857 3d04 	ldr.w	r3, [r7, #-4]!
3418afee:	2b00      	cmp	r3, #0
3418aff0:	d05d      	beq.n	3418b0ae <__multiply+0x146>
3418aff2:	6106      	str	r6, [r0, #16]
3418aff4:	b005      	add	sp, #20
3418aff6:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418affa:	f843 2b04 	str.w	r2, [r3], #4
3418affe:	e7da      	b.n	3418afb6 <__multiply+0x4e>
3418b000:	f8b1 a000 	ldrh.w	sl, [r1]
3418b004:	f1ba 0f00 	cmp.w	sl, #0
3418b008:	d024      	beq.n	3418b054 <__multiply+0xec>
3418b00a:	46e0      	mov	r8, ip
3418b00c:	46a9      	mov	r9, r5
3418b00e:	f04f 0e00 	mov.w	lr, #0
3418b012:	f858 2b04 	ldr.w	r2, [r8], #4
3418b016:	f8d9 4000 	ldr.w	r4, [r9]
3418b01a:	fa1f fb82 	uxth.w	fp, r2
3418b01e:	4543      	cmp	r3, r8
3418b020:	b2a4      	uxth	r4, r4
3418b022:	fb0a 440b 	mla	r4, sl, fp, r4
3418b026:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418b02a:	f8d9 2000 	ldr.w	r2, [r9]
3418b02e:	4474      	add	r4, lr
3418b030:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418b034:	fb0a e20b 	mla	r2, sl, fp, lr
3418b038:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418b03c:	b2a4      	uxth	r4, r4
3418b03e:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418b042:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
3418b046:	f849 4b04 	str.w	r4, [r9], #4
3418b04a:	d8e2      	bhi.n	3418b012 <__multiply+0xaa>
3418b04c:	9a01      	ldr	r2, [sp, #4]
3418b04e:	18aa      	adds	r2, r5, r2
3418b050:	f8c2 e004 	str.w	lr, [r2, #4]
3418b054:	9a03      	ldr	r2, [sp, #12]
3418b056:	3104      	adds	r1, #4
3418b058:	f8b2 8002 	ldrh.w	r8, [r2, #2]
3418b05c:	f1b8 0f00 	cmp.w	r8, #0
3418b060:	d023      	beq.n	3418b0aa <__multiply+0x142>
3418b062:	682a      	ldr	r2, [r5, #0]
3418b064:	46e6      	mov	lr, ip
3418b066:	46aa      	mov	sl, r5
3418b068:	f04f 0b00 	mov.w	fp, #0
3418b06c:	4691      	mov	r9, r2
3418b06e:	f8be 4000 	ldrh.w	r4, [lr]
3418b072:	b292      	uxth	r2, r2
3418b074:	fb08 b404 	mla	r4, r8, r4, fp
3418b078:	eb04 4419 	add.w	r4, r4, r9, lsr #16
3418b07c:	ea42 4204 	orr.w	r2, r2, r4, lsl #16
3418b080:	f84a 2b04 	str.w	r2, [sl], #4
3418b084:	f85e 2b04 	ldr.w	r2, [lr], #4
3418b088:	f8da 9000 	ldr.w	r9, [sl]
3418b08c:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418b090:	4573      	cmp	r3, lr
3418b092:	fa1f f289 	uxth.w	r2, r9
3418b096:	fb08 220b 	mla	r2, r8, fp, r2
3418b09a:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418b09e:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418b0a2:	d8e4      	bhi.n	3418b06e <__multiply+0x106>
3418b0a4:	9c01      	ldr	r4, [sp, #4]
3418b0a6:	192c      	adds	r4, r5, r4
3418b0a8:	6062      	str	r2, [r4, #4]
3418b0aa:	3504      	adds	r5, #4
3418b0ac:	e797      	b.n	3418afde <__multiply+0x76>
3418b0ae:	3e01      	subs	r6, #1
3418b0b0:	e799      	b.n	3418afe6 <__multiply+0x7e>
3418b0b2:	bf00      	nop
3418b0b4:	3418bd62 	.word	0x3418bd62
3418b0b8:	3418bd73 	.word	0x3418bd73

3418b0bc <__pow5mult>:
3418b0bc:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418b0c0:	4617      	mov	r7, r2
3418b0c2:	f012 0203 	ands.w	r2, r2, #3
3418b0c6:	4680      	mov	r8, r0
3418b0c8:	460d      	mov	r5, r1
3418b0ca:	d007      	beq.n	3418b0dc <__pow5mult+0x20>
3418b0cc:	3a01      	subs	r2, #1
3418b0ce:	4c26      	ldr	r4, [pc, #152]	@ (3418b168 <__pow5mult+0xac>)
3418b0d0:	2300      	movs	r3, #0
3418b0d2:	f854 2022 	ldr.w	r2, [r4, r2, lsl #2]
3418b0d6:	f7ff fe9d 	bl	3418ae14 <__multadd>
3418b0da:	4605      	mov	r5, r0
3418b0dc:	10bf      	asrs	r7, r7, #2
3418b0de:	d03f      	beq.n	3418b160 <__pow5mult+0xa4>
3418b0e0:	f8d8 401c 	ldr.w	r4, [r8, #28]
3418b0e4:	b994      	cbnz	r4, 3418b10c <__pow5mult+0x50>
3418b0e6:	2010      	movs	r0, #16
3418b0e8:	f7ff fd7e 	bl	3418abe8 <malloc>
3418b0ec:	4604      	mov	r4, r0
3418b0ee:	f8c8 001c 	str.w	r0, [r8, #28]
3418b0f2:	b930      	cbnz	r0, 3418b102 <__pow5mult+0x46>
3418b0f4:	4602      	mov	r2, r0
3418b0f6:	4b1d      	ldr	r3, [pc, #116]	@ (3418b16c <__pow5mult+0xb0>)
3418b0f8:	f240 11b3 	movw	r1, #435	@ 0x1b3
3418b0fc:	481c      	ldr	r0, [pc, #112]	@ (3418b170 <__pow5mult+0xb4>)
3418b0fe:	f000 fc2b 	bl	3418b958 <__assert_func>
3418b102:	2300      	movs	r3, #0
3418b104:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418b108:	6003      	str	r3, [r0, #0]
3418b10a:	60c3      	str	r3, [r0, #12]
3418b10c:	68a6      	ldr	r6, [r4, #8]
3418b10e:	b946      	cbnz	r6, 3418b122 <__pow5mult+0x66>
3418b110:	f240 2171 	movw	r1, #625	@ 0x271
3418b114:	4640      	mov	r0, r8
3418b116:	f7ff ff11 	bl	3418af3c <__i2b>
3418b11a:	2300      	movs	r3, #0
3418b11c:	4606      	mov	r6, r0
3418b11e:	60a0      	str	r0, [r4, #8]
3418b120:	6003      	str	r3, [r0, #0]
3418b122:	462c      	mov	r4, r5
3418b124:	f04f 0900 	mov.w	r9, #0
3418b128:	f007 0301 	and.w	r3, r7, #1
3418b12c:	107f      	asrs	r7, r7, #1
3418b12e:	b153      	cbz	r3, 3418b146 <__pow5mult+0x8a>
3418b130:	4629      	mov	r1, r5
3418b132:	4632      	mov	r2, r6
3418b134:	4640      	mov	r0, r8
3418b136:	f7ff ff17 	bl	3418af68 <__multiply>
3418b13a:	4621      	mov	r1, r4
3418b13c:	4605      	mov	r5, r0
3418b13e:	4640      	mov	r0, r8
3418b140:	f7ff fe46 	bl	3418add0 <_Bfree>
3418b144:	b167      	cbz	r7, 3418b160 <__pow5mult+0xa4>
3418b146:	6830      	ldr	r0, [r6, #0]
3418b148:	b938      	cbnz	r0, 3418b15a <__pow5mult+0x9e>
3418b14a:	4632      	mov	r2, r6
3418b14c:	4631      	mov	r1, r6
3418b14e:	4640      	mov	r0, r8
3418b150:	f7ff ff0a 	bl	3418af68 <__multiply>
3418b154:	6030      	str	r0, [r6, #0]
3418b156:	f8c0 9000 	str.w	r9, [r0]
3418b15a:	4606      	mov	r6, r0
3418b15c:	462c      	mov	r4, r5
3418b15e:	e7e3      	b.n	3418b128 <__pow5mult+0x6c>
3418b160:	4628      	mov	r0, r5
3418b162:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418b166:	bf00      	nop
3418b168:	3418be24 	.word	0x3418be24
3418b16c:	3418bcf3 	.word	0x3418bcf3
3418b170:	3418bd73 	.word	0x3418bd73

3418b174 <__lshift>:
3418b174:	e92d 4ff8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b178:	460c      	mov	r4, r1
3418b17a:	4607      	mov	r7, r0
3418b17c:	4615      	mov	r5, r2
3418b17e:	ea4f 1a62 	mov.w	sl, r2, asr #5
3418b182:	6923      	ldr	r3, [r4, #16]
3418b184:	6849      	ldr	r1, [r1, #4]
3418b186:	eb03 1862 	add.w	r8, r3, r2, asr #5
3418b18a:	68a3      	ldr	r3, [r4, #8]
3418b18c:	f108 0901 	add.w	r9, r8, #1
3418b190:	454b      	cmp	r3, r9
3418b192:	db0b      	blt.n	3418b1ac <__lshift+0x38>
3418b194:	4638      	mov	r0, r7
3418b196:	f7ff fddd 	bl	3418ad54 <_Balloc>
3418b19a:	4606      	mov	r6, r0
3418b19c:	b948      	cbnz	r0, 3418b1b2 <__lshift+0x3e>
3418b19e:	4602      	mov	r2, r0
3418b1a0:	4b28      	ldr	r3, [pc, #160]	@ (3418b244 <__lshift+0xd0>)
3418b1a2:	f44f 71ef 	mov.w	r1, #478	@ 0x1de
3418b1a6:	4828      	ldr	r0, [pc, #160]	@ (3418b248 <__lshift+0xd4>)
3418b1a8:	f000 fbd6 	bl	3418b958 <__assert_func>
3418b1ac:	3101      	adds	r1, #1
3418b1ae:	005b      	lsls	r3, r3, #1
3418b1b0:	e7ee      	b.n	3418b190 <__lshift+0x1c>
3418b1b2:	2300      	movs	r3, #0
3418b1b4:	f100 0c14 	add.w	ip, r0, #20
3418b1b8:	f100 0210 	add.w	r2, r0, #16
3418b1bc:	4619      	mov	r1, r3
3418b1be:	4553      	cmp	r3, sl
3418b1c0:	db34      	blt.n	3418b22c <__lshift+0xb8>
3418b1c2:	ea2a 7aea 	bic.w	sl, sl, sl, asr #31
3418b1c6:	f104 0314 	add.w	r3, r4, #20
3418b1ca:	6922      	ldr	r2, [r4, #16]
3418b1cc:	f015 0e1f 	ands.w	lr, r5, #31
3418b1d0:	eb0c 0c8a 	add.w	ip, ip, sl, lsl #2
3418b1d4:	eb03 0282 	add.w	r2, r3, r2, lsl #2
3418b1d8:	4661      	mov	r1, ip
3418b1da:	d02b      	beq.n	3418b234 <__lshift+0xc0>
3418b1dc:	f1ce 0a20 	rsb	sl, lr, #32
3418b1e0:	2500      	movs	r5, #0
3418b1e2:	6818      	ldr	r0, [r3, #0]
3418b1e4:	468b      	mov	fp, r1
3418b1e6:	3104      	adds	r1, #4
3418b1e8:	fa00 f00e 	lsl.w	r0, r0, lr
3418b1ec:	4328      	orrs	r0, r5
3418b1ee:	f8cb 0000 	str.w	r0, [fp]
3418b1f2:	f853 5b04 	ldr.w	r5, [r3], #4
3418b1f6:	429a      	cmp	r2, r3
3418b1f8:	fa25 f50a 	lsr.w	r5, r5, sl
3418b1fc:	d8f1      	bhi.n	3418b1e2 <__lshift+0x6e>
3418b1fe:	1b13      	subs	r3, r2, r4
3418b200:	f104 0115 	add.w	r1, r4, #21
3418b204:	3b15      	subs	r3, #21
3418b206:	f023 0303 	bic.w	r3, r3, #3
3418b20a:	428a      	cmp	r2, r1
3418b20c:	bf38      	it	cc
3418b20e:	2300      	movcc	r3, #0
3418b210:	449c      	add	ip, r3
3418b212:	f8cc 5004 	str.w	r5, [ip, #4]
3418b216:	b905      	cbnz	r5, 3418b21a <__lshift+0xa6>
3418b218:	46c1      	mov	r9, r8
3418b21a:	4638      	mov	r0, r7
3418b21c:	4621      	mov	r1, r4
3418b21e:	f8c6 9010 	str.w	r9, [r6, #16]
3418b222:	f7ff fdd5 	bl	3418add0 <_Bfree>
3418b226:	4630      	mov	r0, r6
3418b228:	e8bd 8ff8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b22c:	3301      	adds	r3, #1
3418b22e:	f842 1f04 	str.w	r1, [r2, #4]!
3418b232:	e7c4      	b.n	3418b1be <__lshift+0x4a>
3418b234:	f853 5b04 	ldr.w	r5, [r3], #4
3418b238:	3104      	adds	r1, #4
3418b23a:	429a      	cmp	r2, r3
3418b23c:	f841 5c04 	str.w	r5, [r1, #-4]
3418b240:	d8f8      	bhi.n	3418b234 <__lshift+0xc0>
3418b242:	e7e9      	b.n	3418b218 <__lshift+0xa4>
3418b244:	3418bd62 	.word	0x3418bd62
3418b248:	3418bd73 	.word	0x3418bd73

3418b24c <__mcmp>:
3418b24c:	4603      	mov	r3, r0
3418b24e:	690a      	ldr	r2, [r1, #16]
3418b250:	6900      	ldr	r0, [r0, #16]
3418b252:	1a80      	subs	r0, r0, r2
3418b254:	b530      	push	{r4, r5, lr}
3418b256:	d10e      	bne.n	3418b276 <__mcmp+0x2a>
3418b258:	3314      	adds	r3, #20
3418b25a:	3114      	adds	r1, #20
3418b25c:	eb03 0482 	add.w	r4, r3, r2, lsl #2
3418b260:	eb01 0182 	add.w	r1, r1, r2, lsl #2
3418b264:	f854 5d04 	ldr.w	r5, [r4, #-4]!
3418b268:	f851 2d04 	ldr.w	r2, [r1, #-4]!
3418b26c:	4295      	cmp	r5, r2
3418b26e:	d003      	beq.n	3418b278 <__mcmp+0x2c>
3418b270:	d205      	bcs.n	3418b27e <__mcmp+0x32>
3418b272:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b276:	bd30      	pop	{r4, r5, pc}
3418b278:	42a3      	cmp	r3, r4
3418b27a:	d3f3      	bcc.n	3418b264 <__mcmp+0x18>
3418b27c:	e7fb      	b.n	3418b276 <__mcmp+0x2a>
3418b27e:	2001      	movs	r0, #1
3418b280:	e7f9      	b.n	3418b276 <__mcmp+0x2a>
	...

3418b284 <__mdiff>:
3418b284:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b288:	468a      	mov	sl, r1
3418b28a:	4606      	mov	r6, r0
3418b28c:	4611      	mov	r1, r2
3418b28e:	4614      	mov	r4, r2
3418b290:	4650      	mov	r0, sl
3418b292:	f7ff ffdb 	bl	3418b24c <__mcmp>
3418b296:	1e05      	subs	r5, r0, #0
3418b298:	d112      	bne.n	3418b2c0 <__mdiff+0x3c>
3418b29a:	4629      	mov	r1, r5
3418b29c:	4630      	mov	r0, r6
3418b29e:	f7ff fd59 	bl	3418ad54 <_Balloc>
3418b2a2:	4602      	mov	r2, r0
3418b2a4:	b928      	cbnz	r0, 3418b2b2 <__mdiff+0x2e>
3418b2a6:	4b43      	ldr	r3, [pc, #268]	@ (3418b3b4 <__mdiff+0x130>)
3418b2a8:	f240 2137 	movw	r1, #567	@ 0x237
3418b2ac:	4842      	ldr	r0, [pc, #264]	@ (3418b3b8 <__mdiff+0x134>)
3418b2ae:	f000 fb53 	bl	3418b958 <__assert_func>
3418b2b2:	2301      	movs	r3, #1
3418b2b4:	e9c0 3504 	strd	r3, r5, [r0, #16]
3418b2b8:	4610      	mov	r0, r2
3418b2ba:	b003      	add	sp, #12
3418b2bc:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b2c0:	bfbc      	itt	lt
3418b2c2:	4653      	movlt	r3, sl
3418b2c4:	46a2      	movlt	sl, r4
3418b2c6:	4630      	mov	r0, r6
3418b2c8:	bfb8      	it	lt
3418b2ca:	2501      	movlt	r5, #1
3418b2cc:	f8da 1004 	ldr.w	r1, [sl, #4]
3418b2d0:	bfb4      	ite	lt
3418b2d2:	461c      	movlt	r4, r3
3418b2d4:	2500      	movge	r5, #0
3418b2d6:	f7ff fd3d 	bl	3418ad54 <_Balloc>
3418b2da:	4602      	mov	r2, r0
3418b2dc:	b918      	cbnz	r0, 3418b2e6 <__mdiff+0x62>
3418b2de:	4b35      	ldr	r3, [pc, #212]	@ (3418b3b4 <__mdiff+0x130>)
3418b2e0:	f240 2145 	movw	r1, #581	@ 0x245
3418b2e4:	e7e2      	b.n	3418b2ac <__mdiff+0x28>
3418b2e6:	f8da 7010 	ldr.w	r7, [sl, #16]
3418b2ea:	f10a 0914 	add.w	r9, sl, #20
3418b2ee:	f104 0e14 	add.w	lr, r4, #20
3418b2f2:	6926      	ldr	r6, [r4, #16]
3418b2f4:	60c5      	str	r5, [r0, #12]
3418b2f6:	f100 0514 	add.w	r5, r0, #20
3418b2fa:	f10a 0310 	add.w	r3, sl, #16
3418b2fe:	eb09 0887 	add.w	r8, r9, r7, lsl #2
3418b302:	eb0e 0686 	add.w	r6, lr, r6, lsl #2
3418b306:	46ab      	mov	fp, r5
3418b308:	f04f 0c00 	mov.w	ip, #0
3418b30c:	9301      	str	r3, [sp, #4]
3418b30e:	9b01      	ldr	r3, [sp, #4]
3418b310:	f85e 0b04 	ldr.w	r0, [lr], #4
3418b314:	f853 af04 	ldr.w	sl, [r3, #4]!
3418b318:	4576      	cmp	r6, lr
3418b31a:	9301      	str	r3, [sp, #4]
3418b31c:	fa1f f38a 	uxth.w	r3, sl
3418b320:	4619      	mov	r1, r3
3418b322:	b283      	uxth	r3, r0
3418b324:	ea4f 4010 	mov.w	r0, r0, lsr #16
3418b328:	eba1 0303 	sub.w	r3, r1, r3
3418b32c:	ebc0 401a 	rsb	r0, r0, sl, lsr #16
3418b330:	4463      	add	r3, ip
3418b332:	eb00 4023 	add.w	r0, r0, r3, asr #16
3418b336:	b29b      	uxth	r3, r3
3418b338:	ea4f 4c20 	mov.w	ip, r0, asr #16
3418b33c:	ea43 4300 	orr.w	r3, r3, r0, lsl #16
3418b340:	f84b 3b04 	str.w	r3, [fp], #4
3418b344:	d8e3      	bhi.n	3418b30e <__mdiff+0x8a>
3418b346:	1b33      	subs	r3, r6, r4
3418b348:	3415      	adds	r4, #21
3418b34a:	3b15      	subs	r3, #21
3418b34c:	f023 0303 	bic.w	r3, r3, #3
3418b350:	42a6      	cmp	r6, r4
3418b352:	bf38      	it	cc
3418b354:	2300      	movcc	r3, #0
3418b356:	18e8      	adds	r0, r5, r3
3418b358:	444b      	add	r3, r9
3418b35a:	eba5 0509 	sub.w	r5, r5, r9
3418b35e:	1d1c      	adds	r4, r3, #4
3418b360:	3004      	adds	r0, #4
3418b362:	4626      	mov	r6, r4
3418b364:	4546      	cmp	r6, r8
3418b366:	eb06 0e05 	add.w	lr, r6, r5
3418b36a:	d30e      	bcc.n	3418b38a <__mdiff+0x106>
3418b36c:	f108 0103 	add.w	r1, r8, #3
3418b370:	3301      	adds	r3, #1
3418b372:	1b09      	subs	r1, r1, r4
3418b374:	f021 0103 	bic.w	r1, r1, #3
3418b378:	4598      	cmp	r8, r3
3418b37a:	bf38      	it	cc
3418b37c:	2100      	movcc	r1, #0
3418b37e:	4401      	add	r1, r0
3418b380:	f851 3d04 	ldr.w	r3, [r1, #-4]!
3418b384:	b1a3      	cbz	r3, 3418b3b0 <__mdiff+0x12c>
3418b386:	6117      	str	r7, [r2, #16]
3418b388:	e796      	b.n	3418b2b8 <__mdiff+0x34>
3418b38a:	f856 1b04 	ldr.w	r1, [r6], #4
3418b38e:	46e2      	mov	sl, ip
3418b390:	fa1f fc81 	uxth.w	ip, r1
3418b394:	ea4f 4911 	mov.w	r9, r1, lsr #16
3418b398:	4451      	add	r1, sl
3418b39a:	44d4      	add	ip, sl
3418b39c:	b289      	uxth	r1, r1
3418b39e:	eb09 492c 	add.w	r9, r9, ip, asr #16
3418b3a2:	ea41 4109 	orr.w	r1, r1, r9, lsl #16
3418b3a6:	ea4f 4c29 	mov.w	ip, r9, asr #16
3418b3aa:	f8ce 1000 	str.w	r1, [lr]
3418b3ae:	e7d9      	b.n	3418b364 <__mdiff+0xe0>
3418b3b0:	3f01      	subs	r7, #1
3418b3b2:	e7e5      	b.n	3418b380 <__mdiff+0xfc>
3418b3b4:	3418bd62 	.word	0x3418bd62
3418b3b8:	3418bd73 	.word	0x3418bd73

3418b3bc <__d2b>:
3418b3bc:	e92d 43f7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, lr}
3418b3c0:	460f      	mov	r7, r1
3418b3c2:	2101      	movs	r1, #1
3418b3c4:	4616      	mov	r6, r2
3418b3c6:	ec59 8b10 	vmov	r8, r9, d0
3418b3ca:	f7ff fcc3 	bl	3418ad54 <_Balloc>
3418b3ce:	4604      	mov	r4, r0
3418b3d0:	b930      	cbnz	r0, 3418b3e0 <__d2b+0x24>
3418b3d2:	4602      	mov	r2, r0
3418b3d4:	4b23      	ldr	r3, [pc, #140]	@ (3418b464 <__d2b+0xa8>)
3418b3d6:	f240 310f 	movw	r1, #783	@ 0x30f
3418b3da:	4823      	ldr	r0, [pc, #140]	@ (3418b468 <__d2b+0xac>)
3418b3dc:	f000 fabc 	bl	3418b958 <__assert_func>
3418b3e0:	f3c9 550a 	ubfx	r5, r9, #20, #11
3418b3e4:	f3c9 0313 	ubfx	r3, r9, #0, #20
3418b3e8:	b10d      	cbz	r5, 3418b3ee <__d2b+0x32>
3418b3ea:	f443 1380 	orr.w	r3, r3, #1048576	@ 0x100000
3418b3ee:	9301      	str	r3, [sp, #4]
3418b3f0:	f1b8 0300 	subs.w	r3, r8, #0
3418b3f4:	d023      	beq.n	3418b43e <__d2b+0x82>
3418b3f6:	4668      	mov	r0, sp
3418b3f8:	9300      	str	r3, [sp, #0]
3418b3fa:	f7ff fd72 	bl	3418aee2 <__lo0bits>
3418b3fe:	9900      	ldr	r1, [sp, #0]
3418b400:	b1d8      	cbz	r0, 3418b43a <__d2b+0x7e>
3418b402:	9a01      	ldr	r2, [sp, #4]
3418b404:	f1c0 0320 	rsb	r3, r0, #32
3418b408:	fa02 f303 	lsl.w	r3, r2, r3
3418b40c:	40c2      	lsrs	r2, r0
3418b40e:	430b      	orrs	r3, r1
3418b410:	9201      	str	r2, [sp, #4]
3418b412:	6163      	str	r3, [r4, #20]
3418b414:	9b01      	ldr	r3, [sp, #4]
3418b416:	2b00      	cmp	r3, #0
3418b418:	61a3      	str	r3, [r4, #24]
3418b41a:	bf0c      	ite	eq
3418b41c:	2201      	moveq	r2, #1
3418b41e:	2202      	movne	r2, #2
3418b420:	6122      	str	r2, [r4, #16]
3418b422:	b1a5      	cbz	r5, 3418b44e <__d2b+0x92>
3418b424:	f2a5 4533 	subw	r5, r5, #1075	@ 0x433
3418b428:	4405      	add	r5, r0
3418b42a:	f1c0 0035 	rsb	r0, r0, #53	@ 0x35
3418b42e:	603d      	str	r5, [r7, #0]
3418b430:	6030      	str	r0, [r6, #0]
3418b432:	4620      	mov	r0, r4
3418b434:	b003      	add	sp, #12
3418b436:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418b43a:	6161      	str	r1, [r4, #20]
3418b43c:	e7ea      	b.n	3418b414 <__d2b+0x58>
3418b43e:	a801      	add	r0, sp, #4
3418b440:	f7ff fd4f 	bl	3418aee2 <__lo0bits>
3418b444:	9b01      	ldr	r3, [sp, #4]
3418b446:	3020      	adds	r0, #32
3418b448:	2201      	movs	r2, #1
3418b44a:	6163      	str	r3, [r4, #20]
3418b44c:	e7e8      	b.n	3418b420 <__d2b+0x64>
3418b44e:	f2a0 4032 	subw	r0, r0, #1074	@ 0x432
3418b452:	eb04 0382 	add.w	r3, r4, r2, lsl #2
3418b456:	6038      	str	r0, [r7, #0]
3418b458:	6918      	ldr	r0, [r3, #16]
3418b45a:	f7ff fd23 	bl	3418aea4 <__hi0bits>
3418b45e:	ebc0 1042 	rsb	r0, r0, r2, lsl #5
3418b462:	e7e5      	b.n	3418b430 <__d2b+0x74>
3418b464:	3418bd62 	.word	0x3418bd62
3418b468:	3418bd73 	.word	0x3418bd73

3418b46c <__sfputc_r>:
3418b46c:	6893      	ldr	r3, [r2, #8]
3418b46e:	3b01      	subs	r3, #1
3418b470:	2b00      	cmp	r3, #0
3418b472:	b410      	push	{r4}
3418b474:	6093      	str	r3, [r2, #8]
3418b476:	da08      	bge.n	3418b48a <__sfputc_r+0x1e>
3418b478:	6994      	ldr	r4, [r2, #24]
3418b47a:	42a3      	cmp	r3, r4
3418b47c:	db01      	blt.n	3418b482 <__sfputc_r+0x16>
3418b47e:	290a      	cmp	r1, #10
3418b480:	d103      	bne.n	3418b48a <__sfputc_r+0x1e>
3418b482:	f85d 4b04 	ldr.w	r4, [sp], #4
3418b486:	f7fe bc61 	b.w	34189d4c <__swbuf_r>
3418b48a:	6813      	ldr	r3, [r2, #0]
3418b48c:	1c58      	adds	r0, r3, #1
3418b48e:	6010      	str	r0, [r2, #0]
3418b490:	4608      	mov	r0, r1
3418b492:	7019      	strb	r1, [r3, #0]
3418b494:	f85d 4b04 	ldr.w	r4, [sp], #4
3418b498:	4770      	bx	lr

3418b49a <__sfputs_r>:
3418b49a:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418b49c:	4606      	mov	r6, r0
3418b49e:	460f      	mov	r7, r1
3418b4a0:	4614      	mov	r4, r2
3418b4a2:	18d5      	adds	r5, r2, r3
3418b4a4:	42ac      	cmp	r4, r5
3418b4a6:	d101      	bne.n	3418b4ac <__sfputs_r+0x12>
3418b4a8:	2000      	movs	r0, #0
3418b4aa:	e007      	b.n	3418b4bc <__sfputs_r+0x22>
3418b4ac:	463a      	mov	r2, r7
3418b4ae:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b4b2:	4630      	mov	r0, r6
3418b4b4:	f7ff ffda 	bl	3418b46c <__sfputc_r>
3418b4b8:	1c43      	adds	r3, r0, #1
3418b4ba:	d1f3      	bne.n	3418b4a4 <__sfputs_r+0xa>
3418b4bc:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
	...

3418b4c0 <_vfiprintf_r>:
3418b4c0:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
3418b4c4:	460d      	mov	r5, r1
3418b4c6:	b09c      	sub	sp, #112	@ 0x70
3418b4c8:	4614      	mov	r4, r2
3418b4ca:	461f      	mov	r7, r3
3418b4cc:	4606      	mov	r6, r0
3418b4ce:	b118      	cbz	r0, 3418b4d8 <_vfiprintf_r+0x18>
3418b4d0:	6a03      	ldr	r3, [r0, #32]
3418b4d2:	b90b      	cbnz	r3, 3418b4d8 <_vfiprintf_r+0x18>
3418b4d4:	f7fe fb50 	bl	34189b78 <__sinit>
3418b4d8:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b4da:	07d9      	lsls	r1, r3, #31
3418b4dc:	d405      	bmi.n	3418b4ea <_vfiprintf_r+0x2a>
3418b4de:	89ab      	ldrh	r3, [r5, #12]
3418b4e0:	059a      	lsls	r2, r3, #22
3418b4e2:	d402      	bmi.n	3418b4ea <_vfiprintf_r+0x2a>
3418b4e4:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b4e6:	f7fe fd40 	bl	34189f6a <__retarget_lock_acquire_recursive>
3418b4ea:	89ab      	ldrh	r3, [r5, #12]
3418b4ec:	071b      	lsls	r3, r3, #28
3418b4ee:	d501      	bpl.n	3418b4f4 <_vfiprintf_r+0x34>
3418b4f0:	692b      	ldr	r3, [r5, #16]
3418b4f2:	b99b      	cbnz	r3, 3418b51c <_vfiprintf_r+0x5c>
3418b4f4:	4629      	mov	r1, r5
3418b4f6:	4630      	mov	r0, r6
3418b4f8:	f7fe fc66 	bl	34189dc8 <__swsetup_r>
3418b4fc:	b170      	cbz	r0, 3418b51c <_vfiprintf_r+0x5c>
3418b4fe:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b500:	07dc      	lsls	r4, r3, #31
3418b502:	d504      	bpl.n	3418b50e <_vfiprintf_r+0x4e>
3418b504:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b508:	b01c      	add	sp, #112	@ 0x70
3418b50a:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418b50e:	89ab      	ldrh	r3, [r5, #12]
3418b510:	0598      	lsls	r0, r3, #22
3418b512:	d4f7      	bmi.n	3418b504 <_vfiprintf_r+0x44>
3418b514:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b516:	f7fe fd29 	bl	34189f6c <__retarget_lock_release_recursive>
3418b51a:	e7f3      	b.n	3418b504 <_vfiprintf_r+0x44>
3418b51c:	2300      	movs	r3, #0
3418b51e:	9703      	str	r7, [sp, #12]
3418b520:	f04f 0801 	mov.w	r8, #1
3418b524:	4f6b      	ldr	r7, [pc, #428]	@ (3418b6d4 <_vfiprintf_r+0x214>)
3418b526:	9309      	str	r3, [sp, #36]	@ 0x24
3418b528:	2320      	movs	r3, #32
3418b52a:	f88d 3029 	strb.w	r3, [sp, #41]	@ 0x29
3418b52e:	2330      	movs	r3, #48	@ 0x30
3418b530:	f88d 302a 	strb.w	r3, [sp, #42]	@ 0x2a
3418b534:	4623      	mov	r3, r4
3418b536:	4699      	mov	r9, r3
3418b538:	f813 2b01 	ldrb.w	r2, [r3], #1
3418b53c:	b10a      	cbz	r2, 3418b542 <_vfiprintf_r+0x82>
3418b53e:	2a25      	cmp	r2, #37	@ 0x25
3418b540:	d1f9      	bne.n	3418b536 <_vfiprintf_r+0x76>
3418b542:	ebb9 0a04 	subs.w	sl, r9, r4
3418b546:	d00b      	beq.n	3418b560 <_vfiprintf_r+0xa0>
3418b548:	4653      	mov	r3, sl
3418b54a:	4622      	mov	r2, r4
3418b54c:	4629      	mov	r1, r5
3418b54e:	4630      	mov	r0, r6
3418b550:	f7ff ffa3 	bl	3418b49a <__sfputs_r>
3418b554:	3001      	adds	r0, #1
3418b556:	f000 80a4 	beq.w	3418b6a2 <_vfiprintf_r+0x1e2>
3418b55a:	9a09      	ldr	r2, [sp, #36]	@ 0x24
3418b55c:	4452      	add	r2, sl
3418b55e:	9209      	str	r2, [sp, #36]	@ 0x24
3418b560:	f899 3000 	ldrb.w	r3, [r9]
3418b564:	2b00      	cmp	r3, #0
3418b566:	f000 809c 	beq.w	3418b6a2 <_vfiprintf_r+0x1e2>
3418b56a:	2300      	movs	r3, #0
3418b56c:	f04f 32ff 	mov.w	r2, #4294967295	@ 0xffffffff
3418b570:	f109 0901 	add.w	r9, r9, #1
3418b574:	9304      	str	r3, [sp, #16]
3418b576:	9307      	str	r3, [sp, #28]
3418b578:	f88d 3053 	strb.w	r3, [sp, #83]	@ 0x53
3418b57c:	931a      	str	r3, [sp, #104]	@ 0x68
3418b57e:	e9cd 2305 	strd	r2, r3, [sp, #20]
3418b582:	464c      	mov	r4, r9
3418b584:	2205      	movs	r2, #5
3418b586:	4853      	ldr	r0, [pc, #332]	@ (3418b6d4 <_vfiprintf_r+0x214>)
3418b588:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b58c:	f7fe fcef 	bl	34189f6e <memchr>
3418b590:	9b04      	ldr	r3, [sp, #16]
3418b592:	b9d0      	cbnz	r0, 3418b5ca <_vfiprintf_r+0x10a>
3418b594:	06d9      	lsls	r1, r3, #27
3418b596:	bf44      	itt	mi
3418b598:	2220      	movmi	r2, #32
3418b59a:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418b59e:	071a      	lsls	r2, r3, #28
3418b5a0:	bf44      	itt	mi
3418b5a2:	222b      	movmi	r2, #43	@ 0x2b
3418b5a4:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418b5a8:	f899 2000 	ldrb.w	r2, [r9]
3418b5ac:	2a2a      	cmp	r2, #42	@ 0x2a
3418b5ae:	d013      	beq.n	3418b5d8 <_vfiprintf_r+0x118>
3418b5b0:	9a07      	ldr	r2, [sp, #28]
3418b5b2:	464c      	mov	r4, r9
3418b5b4:	2000      	movs	r0, #0
3418b5b6:	f04f 0c0a 	mov.w	ip, #10
3418b5ba:	4621      	mov	r1, r4
3418b5bc:	f811 3b01 	ldrb.w	r3, [r1], #1
3418b5c0:	3b30      	subs	r3, #48	@ 0x30
3418b5c2:	2b09      	cmp	r3, #9
3418b5c4:	d949      	bls.n	3418b65a <_vfiprintf_r+0x19a>
3418b5c6:	b968      	cbnz	r0, 3418b5e4 <_vfiprintf_r+0x124>
3418b5c8:	e013      	b.n	3418b5f2 <_vfiprintf_r+0x132>
3418b5ca:	1bc0      	subs	r0, r0, r7
3418b5cc:	46a1      	mov	r9, r4
3418b5ce:	fa08 f000 	lsl.w	r0, r8, r0
3418b5d2:	4318      	orrs	r0, r3
3418b5d4:	9004      	str	r0, [sp, #16]
3418b5d6:	e7d4      	b.n	3418b582 <_vfiprintf_r+0xc2>
3418b5d8:	9a03      	ldr	r2, [sp, #12]
3418b5da:	1d11      	adds	r1, r2, #4
3418b5dc:	6812      	ldr	r2, [r2, #0]
3418b5de:	2a00      	cmp	r2, #0
3418b5e0:	9103      	str	r1, [sp, #12]
3418b5e2:	db01      	blt.n	3418b5e8 <_vfiprintf_r+0x128>
3418b5e4:	9207      	str	r2, [sp, #28]
3418b5e6:	e004      	b.n	3418b5f2 <_vfiprintf_r+0x132>
3418b5e8:	4252      	negs	r2, r2
3418b5ea:	f043 0302 	orr.w	r3, r3, #2
3418b5ee:	9207      	str	r2, [sp, #28]
3418b5f0:	9304      	str	r3, [sp, #16]
3418b5f2:	7823      	ldrb	r3, [r4, #0]
3418b5f4:	2b2e      	cmp	r3, #46	@ 0x2e
3418b5f6:	d10a      	bne.n	3418b60e <_vfiprintf_r+0x14e>
3418b5f8:	7863      	ldrb	r3, [r4, #1]
3418b5fa:	2b2a      	cmp	r3, #42	@ 0x2a
3418b5fc:	d132      	bne.n	3418b664 <_vfiprintf_r+0x1a4>
3418b5fe:	9b03      	ldr	r3, [sp, #12]
3418b600:	3402      	adds	r4, #2
3418b602:	1d1a      	adds	r2, r3, #4
3418b604:	681b      	ldr	r3, [r3, #0]
3418b606:	ea43 73e3 	orr.w	r3, r3, r3, asr #31
3418b60a:	9203      	str	r2, [sp, #12]
3418b60c:	9305      	str	r3, [sp, #20]
3418b60e:	f8df 90d4 	ldr.w	r9, [pc, #212]	@ 3418b6e4 <_vfiprintf_r+0x224>
3418b612:	2203      	movs	r2, #3
3418b614:	7821      	ldrb	r1, [r4, #0]
3418b616:	4648      	mov	r0, r9
3418b618:	f7fe fca9 	bl	34189f6e <memchr>
3418b61c:	b138      	cbz	r0, 3418b62e <_vfiprintf_r+0x16e>
3418b61e:	eba0 0009 	sub.w	r0, r0, r9
3418b622:	2240      	movs	r2, #64	@ 0x40
3418b624:	9b04      	ldr	r3, [sp, #16]
3418b626:	3401      	adds	r4, #1
3418b628:	4082      	lsls	r2, r0
3418b62a:	4313      	orrs	r3, r2
3418b62c:	9304      	str	r3, [sp, #16]
3418b62e:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b632:	2206      	movs	r2, #6
3418b634:	4828      	ldr	r0, [pc, #160]	@ (3418b6d8 <_vfiprintf_r+0x218>)
3418b636:	f88d 1028 	strb.w	r1, [sp, #40]	@ 0x28
3418b63a:	f7fe fc98 	bl	34189f6e <memchr>
3418b63e:	2800      	cmp	r0, #0
3418b640:	d03e      	beq.n	3418b6c0 <_vfiprintf_r+0x200>
3418b642:	4826      	ldr	r0, [pc, #152]	@ (3418b6dc <_vfiprintf_r+0x21c>)
3418b644:	bb18      	cbnz	r0, 3418b68e <_vfiprintf_r+0x1ce>
3418b646:	9b03      	ldr	r3, [sp, #12]
3418b648:	3307      	adds	r3, #7
3418b64a:	f023 0307 	bic.w	r3, r3, #7
3418b64e:	3308      	adds	r3, #8
3418b650:	9303      	str	r3, [sp, #12]
3418b652:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418b654:	4403      	add	r3, r0
3418b656:	9309      	str	r3, [sp, #36]	@ 0x24
3418b658:	e76c      	b.n	3418b534 <_vfiprintf_r+0x74>
3418b65a:	fb0c 3202 	mla	r2, ip, r2, r3
3418b65e:	460c      	mov	r4, r1
3418b660:	2001      	movs	r0, #1
3418b662:	e7aa      	b.n	3418b5ba <_vfiprintf_r+0xfa>
3418b664:	2300      	movs	r3, #0
3418b666:	3401      	adds	r4, #1
3418b668:	f04f 0c0a 	mov.w	ip, #10
3418b66c:	4619      	mov	r1, r3
3418b66e:	9305      	str	r3, [sp, #20]
3418b670:	4620      	mov	r0, r4
3418b672:	f810 2b01 	ldrb.w	r2, [r0], #1
3418b676:	3a30      	subs	r2, #48	@ 0x30
3418b678:	2a09      	cmp	r2, #9
3418b67a:	d903      	bls.n	3418b684 <_vfiprintf_r+0x1c4>
3418b67c:	2b00      	cmp	r3, #0
3418b67e:	d0c6      	beq.n	3418b60e <_vfiprintf_r+0x14e>
3418b680:	9105      	str	r1, [sp, #20]
3418b682:	e7c4      	b.n	3418b60e <_vfiprintf_r+0x14e>
3418b684:	fb0c 2101 	mla	r1, ip, r1, r2
3418b688:	4604      	mov	r4, r0
3418b68a:	2301      	movs	r3, #1
3418b68c:	e7f0      	b.n	3418b670 <_vfiprintf_r+0x1b0>
3418b68e:	ab03      	add	r3, sp, #12
3418b690:	462a      	mov	r2, r5
3418b692:	a904      	add	r1, sp, #16
3418b694:	4630      	mov	r0, r6
3418b696:	9300      	str	r3, [sp, #0]
3418b698:	4b11      	ldr	r3, [pc, #68]	@ (3418b6e0 <_vfiprintf_r+0x220>)
3418b69a:	f7fd fe2d 	bl	341892f8 <_printf_float>
3418b69e:	1c43      	adds	r3, r0, #1
3418b6a0:	d1d7      	bne.n	3418b652 <_vfiprintf_r+0x192>
3418b6a2:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b6a4:	07d9      	lsls	r1, r3, #31
3418b6a6:	d405      	bmi.n	3418b6b4 <_vfiprintf_r+0x1f4>
3418b6a8:	89ab      	ldrh	r3, [r5, #12]
3418b6aa:	059a      	lsls	r2, r3, #22
3418b6ac:	d402      	bmi.n	3418b6b4 <_vfiprintf_r+0x1f4>
3418b6ae:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b6b0:	f7fe fc5c 	bl	34189f6c <__retarget_lock_release_recursive>
3418b6b4:	89ab      	ldrh	r3, [r5, #12]
3418b6b6:	065b      	lsls	r3, r3, #25
3418b6b8:	f53f af24 	bmi.w	3418b504 <_vfiprintf_r+0x44>
3418b6bc:	9809      	ldr	r0, [sp, #36]	@ 0x24
3418b6be:	e723      	b.n	3418b508 <_vfiprintf_r+0x48>
3418b6c0:	ab03      	add	r3, sp, #12
3418b6c2:	462a      	mov	r2, r5
3418b6c4:	a904      	add	r1, sp, #16
3418b6c6:	4630      	mov	r0, r6
3418b6c8:	9300      	str	r3, [sp, #0]
3418b6ca:	4b05      	ldr	r3, [pc, #20]	@ (3418b6e0 <_vfiprintf_r+0x220>)
3418b6cc:	f7fe f8a0 	bl	34189810 <_printf_i>
3418b6d0:	e7e5      	b.n	3418b69e <_vfiprintf_r+0x1de>
3418b6d2:	bf00      	nop
3418b6d4:	3418bdcc 	.word	0x3418bdcc
3418b6d8:	3418bdd6 	.word	0x3418bdd6
3418b6dc:	341892f9 	.word	0x341892f9
3418b6e0:	3418b49b 	.word	0x3418b49b
3418b6e4:	3418bdd2 	.word	0x3418bdd2

3418b6e8 <__sflush_r>:
3418b6e8:	f9b1 200c 	ldrsh.w	r2, [r1, #12]
3418b6ec:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418b6f0:	0716      	lsls	r6, r2, #28
3418b6f2:	4605      	mov	r5, r0
3418b6f4:	460c      	mov	r4, r1
3418b6f6:	d451      	bmi.n	3418b79c <__sflush_r+0xb4>
3418b6f8:	684b      	ldr	r3, [r1, #4]
3418b6fa:	2b00      	cmp	r3, #0
3418b6fc:	dc02      	bgt.n	3418b704 <__sflush_r+0x1c>
3418b6fe:	6c0b      	ldr	r3, [r1, #64]	@ 0x40
3418b700:	2b00      	cmp	r3, #0
3418b702:	dd49      	ble.n	3418b798 <__sflush_r+0xb0>
3418b704:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418b706:	2e00      	cmp	r6, #0
3418b708:	d046      	beq.n	3418b798 <__sflush_r+0xb0>
3418b70a:	2300      	movs	r3, #0
3418b70c:	f412 5280 	ands.w	r2, r2, #4096	@ 0x1000
3418b710:	682f      	ldr	r7, [r5, #0]
3418b712:	602b      	str	r3, [r5, #0]
3418b714:	d031      	beq.n	3418b77a <__sflush_r+0x92>
3418b716:	6d62      	ldr	r2, [r4, #84]	@ 0x54
3418b718:	89a3      	ldrh	r3, [r4, #12]
3418b71a:	0759      	lsls	r1, r3, #29
3418b71c:	d505      	bpl.n	3418b72a <__sflush_r+0x42>
3418b71e:	6863      	ldr	r3, [r4, #4]
3418b720:	1ad2      	subs	r2, r2, r3
3418b722:	6b63      	ldr	r3, [r4, #52]	@ 0x34
3418b724:	b10b      	cbz	r3, 3418b72a <__sflush_r+0x42>
3418b726:	6c23      	ldr	r3, [r4, #64]	@ 0x40
3418b728:	1ad2      	subs	r2, r2, r3
3418b72a:	2300      	movs	r3, #0
3418b72c:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418b72e:	6a21      	ldr	r1, [r4, #32]
3418b730:	4628      	mov	r0, r5
3418b732:	47b0      	blx	r6
3418b734:	1c42      	adds	r2, r0, #1
3418b736:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b73a:	d106      	bne.n	3418b74a <__sflush_r+0x62>
3418b73c:	6829      	ldr	r1, [r5, #0]
3418b73e:	291d      	cmp	r1, #29
3418b740:	d845      	bhi.n	3418b7ce <__sflush_r+0xe6>
3418b742:	4a28      	ldr	r2, [pc, #160]	@ (3418b7e4 <__sflush_r+0xfc>)
3418b744:	40ca      	lsrs	r2, r1
3418b746:	07d6      	lsls	r6, r2, #31
3418b748:	d541      	bpl.n	3418b7ce <__sflush_r+0xe6>
3418b74a:	2200      	movs	r2, #0
3418b74c:	04d9      	lsls	r1, r3, #19
3418b74e:	6062      	str	r2, [r4, #4]
3418b750:	6922      	ldr	r2, [r4, #16]
3418b752:	6022      	str	r2, [r4, #0]
3418b754:	d504      	bpl.n	3418b760 <__sflush_r+0x78>
3418b756:	1c42      	adds	r2, r0, #1
3418b758:	d101      	bne.n	3418b75e <__sflush_r+0x76>
3418b75a:	682b      	ldr	r3, [r5, #0]
3418b75c:	b903      	cbnz	r3, 3418b760 <__sflush_r+0x78>
3418b75e:	6560      	str	r0, [r4, #84]	@ 0x54
3418b760:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418b762:	602f      	str	r7, [r5, #0]
3418b764:	b1c1      	cbz	r1, 3418b798 <__sflush_r+0xb0>
3418b766:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418b76a:	4299      	cmp	r1, r3
3418b76c:	d002      	beq.n	3418b774 <__sflush_r+0x8c>
3418b76e:	4628      	mov	r0, r5
3418b770:	f7ff f9f0 	bl	3418ab54 <_free_r>
3418b774:	2300      	movs	r3, #0
3418b776:	6363      	str	r3, [r4, #52]	@ 0x34
3418b778:	e00e      	b.n	3418b798 <__sflush_r+0xb0>
3418b77a:	2301      	movs	r3, #1
3418b77c:	6a21      	ldr	r1, [r4, #32]
3418b77e:	4628      	mov	r0, r5
3418b780:	47b0      	blx	r6
3418b782:	4602      	mov	r2, r0
3418b784:	1c50      	adds	r0, r2, #1
3418b786:	d1c7      	bne.n	3418b718 <__sflush_r+0x30>
3418b788:	682b      	ldr	r3, [r5, #0]
3418b78a:	2b00      	cmp	r3, #0
3418b78c:	d0c4      	beq.n	3418b718 <__sflush_r+0x30>
3418b78e:	2b1d      	cmp	r3, #29
3418b790:	d001      	beq.n	3418b796 <__sflush_r+0xae>
3418b792:	2b16      	cmp	r3, #22
3418b794:	d119      	bne.n	3418b7ca <__sflush_r+0xe2>
3418b796:	602f      	str	r7, [r5, #0]
3418b798:	2000      	movs	r0, #0
3418b79a:	e01d      	b.n	3418b7d8 <__sflush_r+0xf0>
3418b79c:	690f      	ldr	r7, [r1, #16]
3418b79e:	2f00      	cmp	r7, #0
3418b7a0:	d0fa      	beq.n	3418b798 <__sflush_r+0xb0>
3418b7a2:	0793      	lsls	r3, r2, #30
3418b7a4:	680e      	ldr	r6, [r1, #0]
3418b7a6:	600f      	str	r7, [r1, #0]
3418b7a8:	bf0c      	ite	eq
3418b7aa:	694b      	ldreq	r3, [r1, #20]
3418b7ac:	2300      	movne	r3, #0
3418b7ae:	eba6 0807 	sub.w	r8, r6, r7
3418b7b2:	608b      	str	r3, [r1, #8]
3418b7b4:	f1b8 0f00 	cmp.w	r8, #0
3418b7b8:	ddee      	ble.n	3418b798 <__sflush_r+0xb0>
3418b7ba:	4643      	mov	r3, r8
3418b7bc:	463a      	mov	r2, r7
3418b7be:	6a21      	ldr	r1, [r4, #32]
3418b7c0:	4628      	mov	r0, r5
3418b7c2:	6aa6      	ldr	r6, [r4, #40]	@ 0x28
3418b7c4:	47b0      	blx	r6
3418b7c6:	2800      	cmp	r0, #0
3418b7c8:	dc08      	bgt.n	3418b7dc <__sflush_r+0xf4>
3418b7ca:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b7ce:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418b7d2:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b7d6:	81a3      	strh	r3, [r4, #12]
3418b7d8:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418b7dc:	4407      	add	r7, r0
3418b7de:	eba8 0800 	sub.w	r8, r8, r0
3418b7e2:	e7e7      	b.n	3418b7b4 <__sflush_r+0xcc>
3418b7e4:	20400001 	.word	0x20400001

3418b7e8 <_fflush_r>:
3418b7e8:	b538      	push	{r3, r4, r5, lr}
3418b7ea:	690b      	ldr	r3, [r1, #16]
3418b7ec:	4605      	mov	r5, r0
3418b7ee:	460c      	mov	r4, r1
3418b7f0:	b913      	cbnz	r3, 3418b7f8 <_fflush_r+0x10>
3418b7f2:	2500      	movs	r5, #0
3418b7f4:	4628      	mov	r0, r5
3418b7f6:	bd38      	pop	{r3, r4, r5, pc}
3418b7f8:	b118      	cbz	r0, 3418b802 <_fflush_r+0x1a>
3418b7fa:	6a03      	ldr	r3, [r0, #32]
3418b7fc:	b90b      	cbnz	r3, 3418b802 <_fflush_r+0x1a>
3418b7fe:	f7fe f9bb 	bl	34189b78 <__sinit>
3418b802:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b806:	2b00      	cmp	r3, #0
3418b808:	d0f3      	beq.n	3418b7f2 <_fflush_r+0xa>
3418b80a:	6e62      	ldr	r2, [r4, #100]	@ 0x64
3418b80c:	07d0      	lsls	r0, r2, #31
3418b80e:	d404      	bmi.n	3418b81a <_fflush_r+0x32>
3418b810:	0599      	lsls	r1, r3, #22
3418b812:	d402      	bmi.n	3418b81a <_fflush_r+0x32>
3418b814:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418b816:	f7fe fba8 	bl	34189f6a <__retarget_lock_acquire_recursive>
3418b81a:	4628      	mov	r0, r5
3418b81c:	4621      	mov	r1, r4
3418b81e:	f7ff ff63 	bl	3418b6e8 <__sflush_r>
3418b822:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418b824:	4605      	mov	r5, r0
3418b826:	07da      	lsls	r2, r3, #31
3418b828:	d4e4      	bmi.n	3418b7f4 <_fflush_r+0xc>
3418b82a:	89a3      	ldrh	r3, [r4, #12]
3418b82c:	059b      	lsls	r3, r3, #22
3418b82e:	d4e1      	bmi.n	3418b7f4 <_fflush_r+0xc>
3418b830:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418b832:	f7fe fb9b 	bl	34189f6c <__retarget_lock_release_recursive>
3418b836:	e7dd      	b.n	3418b7f4 <_fflush_r+0xc>

3418b838 <__swhatbuf_r>:
3418b838:	b570      	push	{r4, r5, r6, lr}
3418b83a:	460c      	mov	r4, r1
3418b83c:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418b840:	b096      	sub	sp, #88	@ 0x58
3418b842:	4615      	mov	r5, r2
3418b844:	2900      	cmp	r1, #0
3418b846:	461e      	mov	r6, r3
3418b848:	da0a      	bge.n	3418b860 <__swhatbuf_r+0x28>
3418b84a:	89a1      	ldrh	r1, [r4, #12]
3418b84c:	f011 0180 	ands.w	r1, r1, #128	@ 0x80
3418b850:	d113      	bne.n	3418b87a <__swhatbuf_r+0x42>
3418b852:	f44f 6280 	mov.w	r2, #1024	@ 0x400
3418b856:	2000      	movs	r0, #0
3418b858:	6031      	str	r1, [r6, #0]
3418b85a:	602a      	str	r2, [r5, #0]
3418b85c:	b016      	add	sp, #88	@ 0x58
3418b85e:	bd70      	pop	{r4, r5, r6, pc}
3418b860:	466a      	mov	r2, sp
3418b862:	f000 f847 	bl	3418b8f4 <_fstat_r>
3418b866:	2800      	cmp	r0, #0
3418b868:	dbef      	blt.n	3418b84a <__swhatbuf_r+0x12>
3418b86a:	9901      	ldr	r1, [sp, #4]
3418b86c:	f401 4170 	and.w	r1, r1, #61440	@ 0xf000
3418b870:	f5a1 5300 	sub.w	r3, r1, #8192	@ 0x2000
3418b874:	4259      	negs	r1, r3
3418b876:	4159      	adcs	r1, r3
3418b878:	e7eb      	b.n	3418b852 <__swhatbuf_r+0x1a>
3418b87a:	2100      	movs	r1, #0
3418b87c:	2240      	movs	r2, #64	@ 0x40
3418b87e:	e7ea      	b.n	3418b856 <__swhatbuf_r+0x1e>

3418b880 <__smakebuf_r>:
3418b880:	898b      	ldrh	r3, [r1, #12]
3418b882:	b573      	push	{r0, r1, r4, r5, r6, lr}
3418b884:	079e      	lsls	r6, r3, #30
3418b886:	4605      	mov	r5, r0
3418b888:	460c      	mov	r4, r1
3418b88a:	d507      	bpl.n	3418b89c <__smakebuf_r+0x1c>
3418b88c:	f104 0347 	add.w	r3, r4, #71	@ 0x47
3418b890:	6023      	str	r3, [r4, #0]
3418b892:	6123      	str	r3, [r4, #16]
3418b894:	2301      	movs	r3, #1
3418b896:	6163      	str	r3, [r4, #20]
3418b898:	b002      	add	sp, #8
3418b89a:	bd70      	pop	{r4, r5, r6, pc}
3418b89c:	ab01      	add	r3, sp, #4
3418b89e:	466a      	mov	r2, sp
3418b8a0:	f7ff ffca 	bl	3418b838 <__swhatbuf_r>
3418b8a4:	9e00      	ldr	r6, [sp, #0]
3418b8a6:	4628      	mov	r0, r5
3418b8a8:	4631      	mov	r1, r6
3418b8aa:	f7ff f9c7 	bl	3418ac3c <_malloc_r>
3418b8ae:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b8b2:	b938      	cbnz	r0, 3418b8c4 <__smakebuf_r+0x44>
3418b8b4:	059a      	lsls	r2, r3, #22
3418b8b6:	d4ef      	bmi.n	3418b898 <__smakebuf_r+0x18>
3418b8b8:	f023 0303 	bic.w	r3, r3, #3
3418b8bc:	f043 0302 	orr.w	r3, r3, #2
3418b8c0:	81a3      	strh	r3, [r4, #12]
3418b8c2:	e7e3      	b.n	3418b88c <__smakebuf_r+0xc>
3418b8c4:	f043 0380 	orr.w	r3, r3, #128	@ 0x80
3418b8c8:	6020      	str	r0, [r4, #0]
3418b8ca:	81a3      	strh	r3, [r4, #12]
3418b8cc:	9b01      	ldr	r3, [sp, #4]
3418b8ce:	e9c4 0604 	strd	r0, r6, [r4, #16]
3418b8d2:	2b00      	cmp	r3, #0
3418b8d4:	d0e0      	beq.n	3418b898 <__smakebuf_r+0x18>
3418b8d6:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418b8da:	4628      	mov	r0, r5
3418b8dc:	f000 f81c 	bl	3418b918 <_isatty_r>
3418b8e0:	2800      	cmp	r0, #0
3418b8e2:	d0d9      	beq.n	3418b898 <__smakebuf_r+0x18>
3418b8e4:	89a3      	ldrh	r3, [r4, #12]
3418b8e6:	f023 0303 	bic.w	r3, r3, #3
3418b8ea:	f043 0301 	orr.w	r3, r3, #1
3418b8ee:	81a3      	strh	r3, [r4, #12]
3418b8f0:	e7d2      	b.n	3418b898 <__smakebuf_r+0x18>
	...

3418b8f4 <_fstat_r>:
3418b8f4:	b538      	push	{r3, r4, r5, lr}
3418b8f6:	2300      	movs	r3, #0
3418b8f8:	4d06      	ldr	r5, [pc, #24]	@ (3418b914 <_fstat_r+0x20>)
3418b8fa:	4604      	mov	r4, r0
3418b8fc:	4608      	mov	r0, r1
3418b8fe:	4611      	mov	r1, r2
3418b900:	602b      	str	r3, [r5, #0]
3418b902:	f7fd f803 	bl	3418890c <_fstat>
3418b906:	1c43      	adds	r3, r0, #1
3418b908:	d102      	bne.n	3418b910 <_fstat_r+0x1c>
3418b90a:	682b      	ldr	r3, [r5, #0]
3418b90c:	b103      	cbz	r3, 3418b910 <_fstat_r+0x1c>
3418b90e:	6023      	str	r3, [r4, #0]
3418b910:	bd38      	pop	{r3, r4, r5, pc}
3418b912:	bf00      	nop
3418b914:	341d42f0 	.word	0x341d42f0

3418b918 <_isatty_r>:
3418b918:	b538      	push	{r3, r4, r5, lr}
3418b91a:	2300      	movs	r3, #0
3418b91c:	4d05      	ldr	r5, [pc, #20]	@ (3418b934 <_isatty_r+0x1c>)
3418b91e:	4604      	mov	r4, r0
3418b920:	4608      	mov	r0, r1
3418b922:	602b      	str	r3, [r5, #0]
3418b924:	f7fc fff8 	bl	34188918 <_isatty>
3418b928:	1c43      	adds	r3, r0, #1
3418b92a:	d102      	bne.n	3418b932 <_isatty_r+0x1a>
3418b92c:	682b      	ldr	r3, [r5, #0]
3418b92e:	b103      	cbz	r3, 3418b932 <_isatty_r+0x1a>
3418b930:	6023      	str	r3, [r4, #0]
3418b932:	bd38      	pop	{r3, r4, r5, pc}
3418b934:	341d42f0 	.word	0x341d42f0

3418b938 <_sbrk_r>:
3418b938:	b538      	push	{r3, r4, r5, lr}
3418b93a:	2300      	movs	r3, #0
3418b93c:	4d05      	ldr	r5, [pc, #20]	@ (3418b954 <_sbrk_r+0x1c>)
3418b93e:	4604      	mov	r4, r0
3418b940:	4608      	mov	r0, r1
3418b942:	602b      	str	r3, [r5, #0]
3418b944:	f7fc ffec 	bl	34188920 <_sbrk>
3418b948:	1c43      	adds	r3, r0, #1
3418b94a:	d102      	bne.n	3418b952 <_sbrk_r+0x1a>
3418b94c:	682b      	ldr	r3, [r5, #0]
3418b94e:	b103      	cbz	r3, 3418b952 <_sbrk_r+0x1a>
3418b950:	6023      	str	r3, [r4, #0]
3418b952:	bd38      	pop	{r3, r4, r5, pc}
3418b954:	341d42f0 	.word	0x341d42f0

3418b958 <__assert_func>:
3418b958:	b51f      	push	{r0, r1, r2, r3, r4, lr}
3418b95a:	4614      	mov	r4, r2
3418b95c:	461a      	mov	r2, r3
3418b95e:	4b09      	ldr	r3, [pc, #36]	@ (3418b984 <__assert_func+0x2c>)
3418b960:	4605      	mov	r5, r0
3418b962:	681b      	ldr	r3, [r3, #0]
3418b964:	68d8      	ldr	r0, [r3, #12]
3418b966:	b14c      	cbz	r4, 3418b97c <__assert_func+0x24>
3418b968:	4b07      	ldr	r3, [pc, #28]	@ (3418b988 <__assert_func+0x30>)
3418b96a:	9100      	str	r1, [sp, #0]
3418b96c:	4907      	ldr	r1, [pc, #28]	@ (3418b98c <__assert_func+0x34>)
3418b96e:	e9cd 3401 	strd	r3, r4, [sp, #4]
3418b972:	462b      	mov	r3, r5
3418b974:	f000 f842 	bl	3418b9fc <fiprintf>
3418b978:	f000 f852 	bl	3418ba20 <abort>
3418b97c:	4b04      	ldr	r3, [pc, #16]	@ (3418b990 <__assert_func+0x38>)
3418b97e:	461c      	mov	r4, r3
3418b980:	e7f3      	b.n	3418b96a <__assert_func+0x12>
3418b982:	bf00      	nop
3418b984:	341c7818 	.word	0x341c7818
3418b988:	3418bde7 	.word	0x3418bde7
3418b98c:	3418bdf4 	.word	0x3418bdf4
3418b990:	3418be22 	.word	0x3418be22

3418b994 <_calloc_r>:
3418b994:	b570      	push	{r4, r5, r6, lr}
3418b996:	fba1 5402 	umull	r5, r4, r1, r2
3418b99a:	b934      	cbnz	r4, 3418b9aa <_calloc_r+0x16>
3418b99c:	4629      	mov	r1, r5
3418b99e:	f7ff f94d 	bl	3418ac3c <_malloc_r>
3418b9a2:	4606      	mov	r6, r0
3418b9a4:	b928      	cbnz	r0, 3418b9b2 <_calloc_r+0x1e>
3418b9a6:	4630      	mov	r0, r6
3418b9a8:	bd70      	pop	{r4, r5, r6, pc}
3418b9aa:	220c      	movs	r2, #12
3418b9ac:	2600      	movs	r6, #0
3418b9ae:	6002      	str	r2, [r0, #0]
3418b9b0:	e7f9      	b.n	3418b9a6 <_calloc_r+0x12>
3418b9b2:	462a      	mov	r2, r5
3418b9b4:	4621      	mov	r1, r4
3418b9b6:	f7fe fa5b 	bl	34189e70 <memset>
3418b9ba:	e7f4      	b.n	3418b9a6 <_calloc_r+0x12>

3418b9bc <__ascii_mbtowc>:
3418b9bc:	b082      	sub	sp, #8
3418b9be:	b901      	cbnz	r1, 3418b9c2 <__ascii_mbtowc+0x6>
3418b9c0:	a901      	add	r1, sp, #4
3418b9c2:	b142      	cbz	r2, 3418b9d6 <__ascii_mbtowc+0x1a>
3418b9c4:	b14b      	cbz	r3, 3418b9da <__ascii_mbtowc+0x1e>
3418b9c6:	7813      	ldrb	r3, [r2, #0]
3418b9c8:	600b      	str	r3, [r1, #0]
3418b9ca:	7812      	ldrb	r2, [r2, #0]
3418b9cc:	1e10      	subs	r0, r2, #0
3418b9ce:	bf18      	it	ne
3418b9d0:	2001      	movne	r0, #1
3418b9d2:	b002      	add	sp, #8
3418b9d4:	4770      	bx	lr
3418b9d6:	4610      	mov	r0, r2
3418b9d8:	e7fb      	b.n	3418b9d2 <__ascii_mbtowc+0x16>
3418b9da:	f06f 0001 	mvn.w	r0, #1
3418b9de:	e7f8      	b.n	3418b9d2 <__ascii_mbtowc+0x16>

3418b9e0 <__ascii_wctomb>:
3418b9e0:	4603      	mov	r3, r0
3418b9e2:	4608      	mov	r0, r1
3418b9e4:	b141      	cbz	r1, 3418b9f8 <__ascii_wctomb+0x18>
3418b9e6:	2aff      	cmp	r2, #255	@ 0xff
3418b9e8:	d904      	bls.n	3418b9f4 <__ascii_wctomb+0x14>
3418b9ea:	228a      	movs	r2, #138	@ 0x8a
3418b9ec:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b9f0:	601a      	str	r2, [r3, #0]
3418b9f2:	4770      	bx	lr
3418b9f4:	2001      	movs	r0, #1
3418b9f6:	700a      	strb	r2, [r1, #0]
3418b9f8:	4770      	bx	lr
	...

3418b9fc <fiprintf>:
3418b9fc:	b40e      	push	{r1, r2, r3}
3418b9fe:	b503      	push	{r0, r1, lr}
3418ba00:	ab03      	add	r3, sp, #12
3418ba02:	4601      	mov	r1, r0
3418ba04:	4805      	ldr	r0, [pc, #20]	@ (3418ba1c <fiprintf+0x20>)
3418ba06:	f853 2b04 	ldr.w	r2, [r3], #4
3418ba0a:	6800      	ldr	r0, [r0, #0]
3418ba0c:	9301      	str	r3, [sp, #4]
3418ba0e:	f7ff fd57 	bl	3418b4c0 <_vfiprintf_r>
3418ba12:	b002      	add	sp, #8
3418ba14:	f85d eb04 	ldr.w	lr, [sp], #4
3418ba18:	b003      	add	sp, #12
3418ba1a:	4770      	bx	lr
3418ba1c:	341c7818 	.word	0x341c7818

3418ba20 <abort>:
3418ba20:	2006      	movs	r0, #6
3418ba22:	b508      	push	{r3, lr}
3418ba24:	f000 f82c 	bl	3418ba80 <raise>
3418ba28:	2001      	movs	r0, #1
3418ba2a:	f7fc ff49 	bl	341888c0 <_exit>

3418ba2e <_raise_r>:
3418ba2e:	291f      	cmp	r1, #31
3418ba30:	b538      	push	{r3, r4, r5, lr}
3418ba32:	4605      	mov	r5, r0
3418ba34:	460c      	mov	r4, r1
3418ba36:	d904      	bls.n	3418ba42 <_raise_r+0x14>
3418ba38:	2316      	movs	r3, #22
3418ba3a:	6003      	str	r3, [r0, #0]
3418ba3c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418ba40:	bd38      	pop	{r3, r4, r5, pc}
3418ba42:	6bc2      	ldr	r2, [r0, #60]	@ 0x3c
3418ba44:	b112      	cbz	r2, 3418ba4c <_raise_r+0x1e>
3418ba46:	f852 3021 	ldr.w	r3, [r2, r1, lsl #2]
3418ba4a:	b94b      	cbnz	r3, 3418ba60 <_raise_r+0x32>
3418ba4c:	4628      	mov	r0, r5
3418ba4e:	f000 f831 	bl	3418bab4 <_getpid_r>
3418ba52:	4622      	mov	r2, r4
3418ba54:	4601      	mov	r1, r0
3418ba56:	4628      	mov	r0, r5
3418ba58:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418ba5c:	f000 b818 	b.w	3418ba90 <_kill_r>
3418ba60:	2b01      	cmp	r3, #1
3418ba62:	d00a      	beq.n	3418ba7a <_raise_r+0x4c>
3418ba64:	1c59      	adds	r1, r3, #1
3418ba66:	d103      	bne.n	3418ba70 <_raise_r+0x42>
3418ba68:	2316      	movs	r3, #22
3418ba6a:	6003      	str	r3, [r0, #0]
3418ba6c:	2001      	movs	r0, #1
3418ba6e:	e7e7      	b.n	3418ba40 <_raise_r+0x12>
3418ba70:	2100      	movs	r1, #0
3418ba72:	4620      	mov	r0, r4
3418ba74:	f842 1024 	str.w	r1, [r2, r4, lsl #2]
3418ba78:	4798      	blx	r3
3418ba7a:	2000      	movs	r0, #0
3418ba7c:	e7e0      	b.n	3418ba40 <_raise_r+0x12>
	...

3418ba80 <raise>:
3418ba80:	4b02      	ldr	r3, [pc, #8]	@ (3418ba8c <raise+0xc>)
3418ba82:	4601      	mov	r1, r0
3418ba84:	6818      	ldr	r0, [r3, #0]
3418ba86:	f7ff bfd2 	b.w	3418ba2e <_raise_r>
3418ba8a:	bf00      	nop
3418ba8c:	341c7818 	.word	0x341c7818

3418ba90 <_kill_r>:
3418ba90:	b538      	push	{r3, r4, r5, lr}
3418ba92:	2300      	movs	r3, #0
3418ba94:	4d06      	ldr	r5, [pc, #24]	@ (3418bab0 <_kill_r+0x20>)
3418ba96:	4604      	mov	r4, r0
3418ba98:	4608      	mov	r0, r1
3418ba9a:	4611      	mov	r1, r2
3418ba9c:	602b      	str	r3, [r5, #0]
3418ba9e:	f7fc ff05 	bl	341888ac <_kill>
3418baa2:	1c43      	adds	r3, r0, #1
3418baa4:	d102      	bne.n	3418baac <_kill_r+0x1c>
3418baa6:	682b      	ldr	r3, [r5, #0]
3418baa8:	b103      	cbz	r3, 3418baac <_kill_r+0x1c>
3418baaa:	6023      	str	r3, [r4, #0]
3418baac:	bd38      	pop	{r3, r4, r5, pc}
3418baae:	bf00      	nop
3418bab0:	341d42f0 	.word	0x341d42f0

3418bab4 <_getpid_r>:
3418bab4:	f7fc bef8 	b.w	341888a8 <_getpid>

3418bab8 <_init>:
3418bab8:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418baba:	bf00      	nop
3418babc:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418babe:	bc08      	pop	{r3}
3418bac0:	469e      	mov	lr, r3
3418bac2:	4770      	bx	lr

3418bac4 <_fini>:
3418bac4:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418bac6:	bf00      	nop
3418bac8:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418baca:	bc08      	pop	{r3}
3418bacc:	469e      	mov	lr, r3
3418bace:	4770      	bx	lr

Disassembly of section .gnu.sgstubs:

34193a20 <SECURE_SystemCoreClockUpdate>:
34193a20:	e97f e97f 	sg
34193a24:	f7f5 b94c 	b.w	34188cc0 <__acle_se_SECURE_SystemCoreClockUpdate>
	...
