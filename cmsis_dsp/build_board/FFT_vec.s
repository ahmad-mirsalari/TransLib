
build_board/FFT.elf:     file format elf32-littlearm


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
34180768:	341c39e0 	.word	0x341c39e0
3418076c:	00000000 	.word	0x00000000
34180770:	3418c568 	.word	0x3418c568

34180774 <frame_dummy>:
34180774:	b508      	push	{r3, lr}
34180776:	4b03      	ldr	r3, [pc, #12]	@ (34180784 <frame_dummy+0x10>)
34180778:	b11b      	cbz	r3, 34180782 <frame_dummy+0xe>
3418077a:	4903      	ldr	r1, [pc, #12]	@ (34180788 <frame_dummy+0x14>)
3418077c:	4803      	ldr	r0, [pc, #12]	@ (3418078c <frame_dummy+0x18>)
3418077e:	f3af 8000 	nop.w
34180782:	bd08      	pop	{r3, pc}
34180784:	00000000 	.word	0x00000000
34180788:	341c39e4 	.word	0x341c39e4
3418078c:	3418c568 	.word	0x3418c568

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
34180b58:	f009 fd9c 	bl	3418a694 <iprintf>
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
34180c78:	f009 fd0c 	bl	3418a694 <iprintf>
34180c7c:	f8d9 300c 	ldr.w	r3, [r9, #12]
34180c80:	2b00      	cmp	r3, #0
34180c82:	f040 80b9 	bne.w	34180df8 <cmsis_bench_run_all+0x2d8>
34180c86:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180c8a:	ed8d 9b00 	vstr	d9, [sp]
34180c8e:	ec53 2b17 	vmov	r2, r3, d7
34180c92:	4872      	ldr	r0, [pc, #456]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180c94:	f009 fcfe 	bl	3418a694 <iprintf>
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
34180dd4:	f009 fc5e 	bl	3418a694 <iprintf>
34180dd8:	f8d8 300c 	ldr.w	r3, [r8, #12]
34180ddc:	b18b      	cbz	r3, 34180e02 <cmsis_bench_run_all+0x2e2>
34180dde:	4629      	mov	r1, r5
34180de0:	4821      	ldr	r0, [pc, #132]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180de2:	f009 fc57 	bl	3418a694 <iprintf>
34180de6:	4b21      	ldr	r3, [pc, #132]	@ (34180e6c <cmsis_bench_run_all+0x34c>)
34180de8:	459b      	cmp	fp, r3
34180dea:	f47f af59 	bne.w	34180ca0 <cmsis_bench_run_all+0x180>
34180dee:	b00b      	add	sp, #44	@ 0x2c
34180df0:	ecbd 8b08 	vpop	{d8-d11}
34180df4:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180df8:	4629      	mov	r1, r5
34180dfa:	481b      	ldr	r0, [pc, #108]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180dfc:	f009 fc4a 	bl	3418a694 <iprintf>
34180e00:	e74a      	b.n	34180c98 <cmsis_bench_run_all+0x178>
34180e02:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180e06:	ed8d 9b00 	vstr	d9, [sp]
34180e0a:	ec53 2b17 	vmov	r2, r3, d7
34180e0e:	4813      	ldr	r0, [pc, #76]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180e10:	f009 fc40 	bl	3418a694 <iprintf>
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
34180e48:	3418c580 	.word	0x3418c580
34180e4c:	3418c588 	.word	0x3418c588
34180e50:	51eb851f 	.word	0x51eb851f
34180e54:	c28f5c29 	.word	0xc28f5c29
34180e58:	3418c5e4 	.word	0x3418c5e4
34180e5c:	3418c600 	.word	0x3418c600
34180e60:	8f5c28f5 	.word	0x8f5c28f5
34180e64:	341c3a00 	.word	0x341c3a00
34180e68:	3418c5f8 	.word	0x3418c5f8
34180e6c:	3418c69c 	.word	0x3418c69c
34180e70:	3418c6d8 	.word	0x3418c6d8
34180e74:	3418c690 	.word	0x3418c690

34180e78 <__io_putchar>:
34180e78:	b500      	push	{lr}
34180e7a:	b083      	sub	sp, #12
34180e7c:	9001      	str	r0, [sp, #4]
34180e7e:	f64f 73ff 	movw	r3, #65535	@ 0xffff
34180e82:	2201      	movs	r2, #1
34180e84:	a901      	add	r1, sp, #4
34180e86:	4803      	ldr	r0, [pc, #12]	@ (34180e94 <__io_putchar+0x1c>)
34180e88:	f007 f862 	bl	34187f50 <HAL_UART_Transmit>
34180e8c:	9801      	ldr	r0, [sp, #4]
34180e8e:	b003      	add	sp, #12
34180e90:	bd00      	pop	{pc}
34180e92:	bf00      	nop
34180e94:	341c7600 	.word	0x341c7600

34180e98 <Error_Handler>:
34180e98:	2001      	movs	r0, #1
34180e9a:	b508      	push	{r3, lr}
34180e9c:	f007 fcaa 	bl	341887f4 <BSP_LED_On>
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
34180eb2:	f009 fd35 	bl	3418a920 <memset>
34180eb6:	2240      	movs	r2, #64	@ 0x40
34180eb8:	2100      	movs	r1, #0
34180eba:	4668      	mov	r0, sp
34180ebc:	f009 fd30 	bl	3418a920 <memset>
34180ec0:	2000      	movs	r0, #0
34180ec2:	f001 fad5 	bl	34182470 <HAL_PWREx_ConfigSupply>
34180ec6:	2800      	cmp	r0, #0
34180ec8:	d159      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180eca:	f001 faeb 	bl	341824a4 <HAL_PWREx_ControlVoltageScaling>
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
34180eea:	f001 fc39 	bl	34182760 <HAL_RCC_OscConfig>
34180eee:	2800      	cmp	r0, #0
34180ef0:	d145      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180ef2:	4668      	mov	r0, sp
34180ef4:	f002 fb04 	bl	34183500 <HAL_RCC_GetClockConfig>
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
34180f2a:	f001 fc19 	bl	34182760 <HAL_RCC_OscConfig>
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
34180f5e:	f002 f907 	bl	34183170 <HAL_RCC_ClockConfig>
34180f62:	b960      	cbnz	r0, 34180f7e <SystemClock_Config+0xd6>
34180f64:	b037      	add	sp, #220	@ 0xdc
34180f66:	bd30      	pop	{r4, r5, pc}
34180f68:	2403      	movs	r4, #3
34180f6a:	2500      	movs	r5, #0
34180f6c:	2300      	movs	r3, #0
34180f6e:	4668      	mov	r0, sp
34180f70:	e9cd 4500 	strd	r4, r5, [sp]
34180f74:	9302      	str	r3, [sp, #8]
34180f76:	f002 f8fb 	bl	34183170 <HAL_RCC_ClockConfig>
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
3418106c:	f000 ff76 	bl	34181f5c <HAL_Init>
34181070:	f7ff ff1a 	bl	34180ea8 <SystemClock_Config>
34181074:	2001      	movs	r0, #1
34181076:	f007 fb8b 	bl	34188790 <BSP_LED_Init>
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
3418109c:	f001 f9e2 	bl	34182464 <HAL_GPIO_WritePin>
341810a0:	ed9f 6b21 	vldr	d6, [pc, #132]	@ 34181128 <main+0x150>
341810a4:	ed9f 7b22 	vldr	d7, [pc, #136]	@ 34181130 <main+0x158>
341810a8:	ad02      	add	r5, sp, #8
341810aa:	4629      	mov	r1, r5
341810ac:	482c      	ldr	r0, [pc, #176]	@ (34181160 <main+0x188>)
341810ae:	ed8d 7f02 	vstrw.32	q3, [sp, #8]
341810b2:	f000 ffdd 	bl	34182070 <HAL_GPIO_Init>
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
341810de:	f007 f94f 	bl	34188380 <HAL_UART_Init>
341810e2:	4601      	mov	r1, r0
341810e4:	b9d8      	cbnz	r0, 3418111e <main+0x146>
341810e6:	481f      	ldr	r0, [pc, #124]	@ (34181164 <main+0x18c>)
341810e8:	f007 faca 	bl	34188680 <HAL_UARTEx_SetTxFifoThreshold>
341810ec:	4601      	mov	r1, r0
341810ee:	b9b0      	cbnz	r0, 3418111e <main+0x146>
341810f0:	481c      	ldr	r0, [pc, #112]	@ (34181164 <main+0x18c>)
341810f2:	f007 fb09 	bl	34188708 <HAL_UARTEx_SetRxFifoThreshold>
341810f6:	b990      	cbnz	r0, 3418111e <main+0x146>
341810f8:	481a      	ldr	r0, [pc, #104]	@ (34181164 <main+0x18c>)
341810fa:	f007 faa3 	bl	34188644 <HAL_UARTEx_DisableFifoMode>
341810fe:	b970      	cbnz	r0, 3418111e <main+0x146>
34181100:	481a      	ldr	r0, [pc, #104]	@ (3418116c <main+0x194>)
34181102:	f009 fb2f 	bl	3418a764 <puts>
34181106:	f001 ffe3 	bl	341830d0 <HAL_RCC_GetCpuClockFreq>
3418110a:	4601      	mov	r1, r0
3418110c:	4818      	ldr	r0, [pc, #96]	@ (34181170 <main+0x198>)
3418110e:	f009 fac1 	bl	3418a694 <iprintf>
34181112:	f7ff fd05 	bl	34180b20 <cmsis_bench_run_all>
34181116:	4817      	ldr	r0, [pc, #92]	@ (34181174 <main+0x19c>)
34181118:	f009 fb24 	bl	3418a764 <puts>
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
34181164:	341c7600 	.word	0x341c7600
34181168:	52001000 	.word	0x52001000
3418116c:	3418c610 	.word	0x3418c610
34181170:	3418c61c 	.word	0x3418c61c
34181174:	3418c634 	.word	0x3418c634

34181178 <run_translib>:
34181178:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418117c:	2400      	movs	r4, #0
3418117e:	f04f 0e40 	mov.w	lr, #64	@ 0x40
34181182:	f240 0300 	movw	r3, #0
34181186:	ed2d 8b10 	vpush	{d8-d15}
3418118a:	4a83      	ldr	r2, [pc, #524]	@ (34181398 <run_translib+0x220>)
3418118c:	f04e e001 	dls	lr, lr
34181190:	4616      	mov	r6, r2
34181192:	4615      	mov	r5, r2
34181194:	4620      	mov	r0, r4
34181196:	ee0a 3990 	vmov.f16	s21, r3
3418119a:	4b80      	ldr	r3, [pc, #512]	@ (3418139c <run_translib+0x224>)
3418119c:	4980      	ldr	r1, [pc, #512]	@ (341813a0 <run_translib+0x228>)
3418119e:	b085      	sub	sp, #20
341811a0:	601c      	str	r4, [r3, #0]
341811a2:	4b80      	ldr	r3, [pc, #512]	@ (341813a4 <run_translib+0x22c>)
341811a4:	edd1 7900 	vldr.16	s15, [r1]
341811a8:	1c91      	adds	r1, r2, #2
341811aa:	f503 773f 	add.w	r7, r3, #764	@ 0x2fc
341811ae:	ed97 3900 	vldr.16	s6, [r7]
341811b2:	f503 777f 	add.w	r7, r3, #1020	@ 0x3fc
341811b6:	edd7 3900 	vldr.16	s7, [r7]
341811ba:	f203 47fc 	addw	r7, r3, #1276	@ 0x4fc
341811be:	edd7 4900 	vldr.16	s9, [r7]
341811c2:	f203 57fc 	addw	r7, r3, #1532	@ 0x5fc
341811c6:	edd7 6900 	vldr.16	s13, [r7]
341811ca:	f203 67fc 	addw	r7, r3, #1788	@ 0x6fc
341811ce:	ed93 49fe 	vldr.16	s8, [r3, #508]	@ 0x1fc
341811d2:	ed13 7902 	vldr.16	s14, [r3, #-4]
341811d6:	ed93 697e 	vldr.16	s12, [r3, #252]	@ 0xfc
341811da:	edd7 5900 	vldr.16	s11, [r7]
341811de:	ee36 5903 	vadd.f16	s10, s12, s6
341811e2:	ee34 99a5 	vadd.f16	s18, s9, s11
341811e6:	ee34 8926 	vadd.f16	s16, s8, s13
341811ea:	ee75 59e4 	vsub.f16	s11, s11, s9
341811ee:	ee76 69c4 	vsub.f16	s13, s13, s8
341811f2:	ee77 4923 	vadd.f16	s9, s14, s7
341811f6:	ee36 6943 	vsub.f16	s12, s12, s6
341811fa:	ee78 0924 	vadd.f16	s1, s16, s9
341811fe:	ee39 1945 	vsub.f16	s2, s18, s10
34181202:	ee74 49c8 	vsub.f16	s9, s9, s16
34181206:	ee37 7963 	vsub.f16	s14, s14, s7
3418120a:	eeb0 8a66 	vmov.f32	s16, s13
3418120e:	ee36 0925 	vadd.f16	s0, s12, s11
34181212:	eea7 8981 	vfma.f16	s16, s15, s2
34181216:	eed7 6981 	vfnms.f16	s13, s15, s2
3418121a:	eeb0 1a47 	vmov.f32	s2, s14
3418121e:	eb01 0740 	add.w	r7, r1, r0, lsl #1
34181222:	ed97 2900 	vldr.16	s4, [r7]
34181226:	eb01 0780 	add.w	r7, r1, r0, lsl #2
3418122a:	edd7 1900 	vldr.16	s3, [r7]
3418122e:	eb01 0744 	add.w	r7, r1, r4, lsl #1
34181232:	edd7 2900 	vldr.16	s5, [r7]
34181236:	ee75 59c6 	vsub.f16	s11, s11, s12
3418123a:	eea0 1927 	vfma.f16	s2, s0, s15
3418123e:	eea0 7967 	vfms.f16	s14, s0, s15
34181242:	ee30 69c5 	vsub.f16	s12, s1, s10
34181246:	ed95 3901 	vldr.16	s6, [r5, #2]
3418124a:	eb01 0784 	add.w	r7, r1, r4, lsl #2
3418124e:	edd7 3900 	vldr.16	s7, [r7]
34181252:	ed96 4901 	vldr.16	s8, [r6, #2]
34181256:	eb02 0740 	add.w	r7, r2, r0, lsl #1
3418125a:	edd7 b900 	vldr.16	s23, [r7]
3418125e:	eb02 0780 	add.w	r7, r2, r0, lsl #2
34181262:	edd7 c900 	vldr.16	s25, [r7]
34181266:	eb02 0744 	add.w	r7, r2, r4, lsl #1
3418126a:	ed97 b900 	vldr.16	s22, [r7]
3418126e:	ee35 5920 	vadd.f16	s10, s10, s1
34181272:	eb02 0784 	add.w	r7, r2, r4, lsl #2
34181276:	ee21 f9e5 	vnmul.f16	s30, s3, s11
3418127a:	ee62 e948 	vnmul.f16	s29, s4, s16
3418127e:	ee22 e9e6 	vnmul.f16	s28, s5, s13
34181282:	ee64 19a1 	vmul.f16	s3, s9, s3
34181286:	ee21 2902 	vmul.f16	s4, s2, s4
3418128a:	ed97 c900 	vldr.16	s24, [r7]
3418128e:	ee67 2922 	vmul.f16	s5, s14, s5
34181292:	eb02 07c0 	add.w	r7, r2, r0, lsl #3
34181296:	edd7 8900 	vldr.16	s17, [r7]
3418129a:	ee36 6949 	vsub.f16	s12, s12, s18
3418129e:	eb01 07c0 	add.w	r7, r1, r0, lsl #3
341812a2:	ed97 d900 	vldr.16	s26, [r7]
341812a6:	ed95 a900 	vldr.16	s20, [r5]
341812aa:	ee66 d983 	vmul.f16	s27, s13, s6
341812ae:	ee27 3903 	vmul.f16	s6, s14, s6
341812b2:	ee25 09a3 	vmul.f16	s0, s11, s7
341812b6:	ee64 39a3 	vmul.f16	s7, s9, s7
341812ba:	edd6 9900 	vldr.16	s19, [r6]
341812be:	ee68 0904 	vmul.f16	s1, s16, s8
341812c2:	ee21 4904 	vmul.f16	s8, s2, s8
341812c6:	ee35 5909 	vadd.f16	s10, s10, s18
341812ca:	eea4 f9ac 	vfma.f16	s30, s9, s25
341812ce:	eee5 19ac 	vfma.f16	s3, s11, s25
341812d2:	eee1 e92b 	vfma.f16	s29, s2, s23
341812d6:	eea8 292b 	vfma.f16	s4, s16, s23
341812da:	eea7 e90b 	vfma.f16	s28, s14, s22
341812de:	eee6 298b 	vfma.f16	s5, s13, s22
341812e2:	ee66 8928 	vmul.f16	s17, s12, s17
341812e6:	ee26 690d 	vmul.f16	s12, s12, s26
341812ea:	eee7 d90a 	vfma.f16	s27, s14, s20
341812ee:	eea6 39ca 	vfms.f16	s6, s13, s20
341812f2:	eea4 098c 	vfma.f16	s0, s9, s24
341812f6:	eee5 39cc 	vfms.f16	s7, s11, s24
341812fa:	eee1 0929 	vfma.f16	s1, s2, s19
341812fe:	eea8 4969 	vfms.f16	s8, s16, s19
34181302:	ed43 a901 	vstr.16	s21, [r3, #-2]
34181306:	3304      	adds	r3, #4
34181308:	f503 773e 	add.w	r7, r3, #760	@ 0x2f8
3418130c:	ed03 5904 	vstr.16	s10, [r3, #-8]
34181310:	ed83 f9fc 	vstr.16	s30, [r3, #504]	@ 0x1f8
34181314:	edc3 19fd 	vstr.16	s3, [r3, #506]	@ 0x1fa
34181318:	edc3 e97c 	vstr.16	s29, [r3, #248]	@ 0xf8
3418131c:	ed83 297d 	vstr.16	s4, [r3, #250]	@ 0xfa
34181320:	ed87 e900 	vstr.16	s28, [r7]
34181324:	f203 27fa 	addw	r7, r3, #762	@ 0x2fa
34181328:	edc7 2900 	vstr.16	s5, [r7]
3418132c:	f503 777e 	add.w	r7, r3, #1016	@ 0x3f8
34181330:	edc7 8900 	vstr.16	s17, [r7]
34181334:	f203 37fa 	addw	r7, r3, #1018	@ 0x3fa
34181338:	ed87 6900 	vstr.16	s12, [r7]
3418133c:	f503 679f 	add.w	r7, r3, #1272	@ 0x4f8
34181340:	edc7 d900 	vstr.16	s27, [r7]
34181344:	f203 47fa 	addw	r7, r3, #1274	@ 0x4fa
34181348:	ed87 3900 	vstr.16	s6, [r7]
3418134c:	f503 67bf 	add.w	r7, r3, #1528	@ 0x5f8
34181350:	ed87 0900 	vstr.16	s0, [r7]
34181354:	f203 57fa 	addw	r7, r3, #1530	@ 0x5fa
34181358:	edc7 3900 	vstr.16	s7, [r7]
3418135c:	f503 67df 	add.w	r7, r3, #1784	@ 0x6f8
34181360:	edc7 0900 	vstr.16	s1, [r7]
34181364:	f203 67fa 	addw	r7, r3, #1786	@ 0x6fa
34181368:	ed87 4900 	vstr.16	s8, [r7]
3418136c:	3002      	adds	r0, #2
3418136e:	3406      	adds	r4, #6
34181370:	3514      	adds	r5, #20
34181372:	361c      	adds	r6, #28
34181374:	f00f c8e7 	le	lr, 341811aa <run_translib+0x32>
34181378:	2720      	movs	r7, #32
3418137a:	eef1 9967 	vneg.f16	s19, s15
3418137e:	f8df c028 	ldr.w	ip, [pc, #40]	@ 341813a8 <run_translib+0x230>
34181382:	2400      	movs	r4, #0
34181384:	f04f 0e08 	mov.w	lr, #8
34181388:	4616      	mov	r6, r2
3418138a:	4615      	mov	r5, r2
3418138c:	4620      	mov	r0, r4
3418138e:	f04e e001 	dls	lr, lr
34181392:	eb0c 0307 	add.w	r3, ip, r7
34181396:	e009      	b.n	341813ac <run_translib+0x234>
34181398:	341c0c04 	.word	0x341c0c04
3418139c:	341c7694 	.word	0x341c7694
341813a0:	341c0800 	.word	0x341c0800
341813a4:	341c7ec4 	.word	0x341c7ec4
341813a8:	341c7ea0 	.word	0x341c7ea0
341813ac:	ed93 7950 	vldr.16	s14, [r3, #160]	@ 0xa0
341813b0:	edd3 5931 	vldr.16	s11, [r3, #98]	@ 0x62
341813b4:	edd3 6951 	vldr.16	s13, [r3, #162]	@ 0xa2
341813b8:	ed93 6970 	vldr.16	s12, [r3, #224]	@ 0xe0
341813bc:	edd3 2911 	vldr.16	s5, [r3, #34]	@ 0x22
341813c0:	ed93 8971 	vldr.16	s16, [r3, #226]	@ 0xe2
341813c4:	ed93 3921 	vldr.16	s6, [r3, #66]	@ 0x42
341813c8:	ed93 2961 	vldr.16	s4, [r3, #194]	@ 0xc2
341813cc:	edd3 4901 	vldr.16	s9, [r3, #2]
341813d0:	edd3 1941 	vldr.16	s3, [r3, #130]	@ 0x82
341813d4:	ed93 5930 	vldr.16	s10, [r3, #96]	@ 0x60
341813d8:	ed93 4920 	vldr.16	s8, [r3, #64]	@ 0x40
341813dc:	ed93 1940 	vldr.16	s2, [r3, #128]	@ 0x80
341813e0:	edd3 3910 	vldr.16	s7, [r3, #32]
341813e4:	ee36 9988 	vadd.f16	s18, s13, s16
341813e8:	ee37 c906 	vadd.f16	s24, s14, s12
341813ec:	ee32 09a5 	vadd.f16	s0, s5, s11
341813f0:	ee36 6947 	vsub.f16	s12, s12, s14
341813f4:	ee38 8966 	vsub.f16	s16, s16, s13
341813f8:	ed93 7960 	vldr.16	s14, [r3, #192]	@ 0xc0
341813fc:	edd3 6900 	vldr.16	s13, [r3]
34181400:	ee74 0907 	vadd.f16	s1, s8, s14
34181404:	ee33 a985 	vadd.f16	s20, s7, s10
34181408:	ee72 29e5 	vsub.f16	s5, s5, s11
3418140c:	ee73 39c5 	vsub.f16	s7, s7, s10
34181410:	ee74 c9c3 	vsub.f16	s25, s9, s6
34181414:	ee76 5981 	vadd.f16	s11, s13, s2
34181418:	ee34 5983 	vadd.f16	s10, s9, s6
3418141c:	ee76 69c1 	vsub.f16	s13, s13, s2
34181420:	ee37 7944 	vsub.f16	s14, s14, s8
34181424:	ee39 1940 	vsub.f16	s2, s18, s0
34181428:	ee34 49e1 	vsub.f16	s8, s9, s3
3418142c:	ee33 b942 	vsub.f16	s22, s6, s4
34181430:	ee72 8943 	vsub.f16	s17, s4, s6
34181434:	ee7c a94a 	vsub.f16	s21, s24, s20
34181438:	ee32 3988 	vadd.f16	s6, s5, s16
3418143c:	ee73 b986 	vadd.f16	s23, s7, s12
34181440:	ee30 0909 	vadd.f16	s0, s0, s18
34181444:	ee3a a90c 	vadd.f16	s20, s20, s24
34181448:	ee36 9963 	vsub.f16	s18, s12, s7
3418144c:	ee38 8962 	vsub.f16	s16, s16, s5
34181450:	ee75 49a0 	vadd.f16	s9, s11, s1
34181454:	eee7 8981 	vfma.f16	s17, s15, s2
34181458:	eea7 b981 	vfma.f16	s22, s15, s2
3418145c:	ee3c 69a1 	vadd.f16	s12, s25, s3
34181460:	ee75 59e0 	vsub.f16	s11, s11, s1
34181464:	ee35 5921 	vadd.f16	s10, s10, s3
34181468:	eeb0 ca44 	vmov.f32	s24, s8
3418146c:	eeb0 1a47 	vmov.f32	s2, s14
34181470:	eb01 0840 	add.w	r8, r1, r0, lsl #1
34181474:	edd8 1900 	vldr.16	s3, [r8]
34181478:	eb01 0880 	add.w	r8, r1, r0, lsl #2
3418147c:	eea7 c983 	vfma.f16	s24, s15, s6
34181480:	eea9 4983 	vfma.f16	s8, s19, s6
34181484:	eea7 19aa 	vfma.f16	s2, s15, s21
34181488:	ee35 5902 	vadd.f16	s10, s10, s4
3418148c:	ee36 6942 	vsub.f16	s12, s12, s4
34181490:	ee97 79aa 	vfnms.f16	s14, s15, s21
34181494:	ed98 2900 	vldr.16	s4, [r8]
34181498:	ee78 c925 	vadd.f16	s25, s16, s11
3418149c:	eef0 0a66 	vmov.f32	s1, s13
341814a0:	ee75 59c8 	vsub.f16	s11, s11, s16
341814a4:	eeeb 69a9 	vfma.f16	s13, s23, s19
341814a8:	eb01 0844 	add.w	r8, r1, r4, lsl #1
341814ac:	ed98 3900 	vldr.16	s6, [r8]
341814b0:	eb01 08c0 	add.w	r8, r1, r0, lsl #3
341814b4:	edd8 2900 	vldr.16	s5, [r8]
341814b8:	eb01 0884 	add.w	r8, r1, r4, lsl #2
341814bc:	edd8 3900 	vldr.16	s7, [r8]
341814c0:	eb02 0840 	add.w	r8, r2, r0, lsl #1
341814c4:	ed98 f900 	vldr.16	s30, [r8]
341814c8:	eb02 0880 	add.w	r8, r2, r0, lsl #2
341814cc:	ee34 e9ca 	vsub.f16	s28, s9, s20
341814d0:	ee76 a98b 	vadd.f16	s21, s13, s22
341814d4:	edd8 e900 	vldr.16	s29, [r8]
341814d8:	ee76 69cb 	vsub.f16	s13, s13, s22
341814dc:	ee74 498a 	vadd.f16	s9, s9, s20
341814e0:	ee3c b941 	vsub.f16	s22, s24, s2
341814e4:	ee34 a947 	vsub.f16	s20, s8, s14
341814e8:	ee31 190c 	vadd.f16	s2, s2, s24
341814ec:	ee37 7904 	vadd.f16	s14, s14, s8
341814f0:	ee36 c949 	vsub.f16	s24, s12, s18
341814f4:	eee7 09ab 	vfma.f16	s1, s15, s23
341814f8:	ee36 6909 	vadd.f16	s12, s12, s18
341814fc:	ee25 9982 	vmul.f16	s18, s11, s4
34181500:	eb02 0844 	add.w	r8, r2, r4, lsl #1
34181504:	ed98 d900 	vldr.16	s26, [r8]
34181508:	eb02 08c0 	add.w	r8, r2, r0, lsl #3
3418150c:	ee75 f940 	vsub.f16	s31, s10, s0
34181510:	ee70 b9a8 	vadd.f16	s23, s1, s17
34181514:	edd8 d900 	vldr.16	s27, [r8]
34181518:	ee70 09e8 	vsub.f16	s1, s1, s17
3418151c:	ed96 4901 	vldr.16	s8, [r6, #2]
34181520:	ee6e 8922 	vmul.f16	s17, s28, s5
34181524:	ee22 2946 	vnmul.f16	s4, s4, s12
34181528:	eea6 992e 	vfma.f16	s18, s12, s29
3418152c:	ee23 6947 	vnmul.f16	s12, s6, s14
34181530:	ee26 3983 	vmul.f16	s6, s13, s6
34181534:	35a0      	adds	r5, #160	@ 0xa0
34181536:	ee35 5900 	vadd.f16	s10, s10, s0
3418153a:	ee62 29ef 	vnmul.f16	s5, s5, s31
3418153e:	eeef 89ad 	vfma.f16	s17, s31, s27
34181542:	eea7 390d 	vfma.f16	s6, s14, s26
34181546:	ee64 f94b 	vnmul.f16	s31, s8, s22
3418154a:	ed96 7900 	vldr.16	s14, [r6]
3418154e:	edc3 4900 	vstr.16	s9, [r3]
34181552:	ee2b 4984 	vmul.f16	s8, s23, s8
34181556:	ed55 494f 	vldr.16	s9, [r5, #-158]	@ 0xffffff62
3418155a:	eb02 0884 	add.w	r8, r2, r4, lsl #2
3418155e:	ee2c 89a3 	vmul.f16	s16, s25, s7
34181562:	ee24 09ca 	vnmul.f16	s0, s9, s20
34181566:	eea6 698d 	vfma.f16	s12, s13, s26
3418156a:	eeeb f987 	vfma.f16	s31, s23, s14
3418156e:	edd8 6900 	vldr.16	s13, [r8]
34181572:	eeab 4907 	vfma.f16	s8, s22, s14
34181576:	ed83 5901 	vstr.16	s10, [r3, #2]
3418157a:	ed15 7950 	vldr.16	s14, [r5, #-160]	@ 0xffffff60
3418157e:	ee21 59c1 	vnmul.f16	s10, s3, s2
34181582:	ee63 39cc 	vnmul.f16	s7, s7, s24
34181586:	ee60 19a1 	vmul.f16	s3, s1, s3
3418158a:	ee6a 49a4 	vmul.f16	s9, s21, s9
3418158e:	eea0 598f 	vfma.f16	s10, s1, s30
34181592:	eee1 190f 	vfma.f16	s3, s2, s30
34181596:	eea5 29ae 	vfma.f16	s4, s11, s29
3418159a:	eeee 292d 	vfma.f16	s5, s28, s27
3418159e:	eeec 39a6 	vfma.f16	s7, s25, s13
341815a2:	eeac 8926 	vfma.f16	s16, s24, s13
341815a6:	eeaa 0987 	vfma.f16	s0, s21, s14
341815aa:	eeea 4907 	vfma.f16	s9, s20, s14
341815ae:	3304      	adds	r3, #4
341815b0:	ed83 590e 	vstr.16	s10, [r3, #28]
341815b4:	36e0      	adds	r6, #224	@ 0xe0
341815b6:	edc3 190f 	vstr.16	s3, [r3, #30]
341815ba:	ed83 291e 	vstr.16	s4, [r3, #60]	@ 0x3c
341815be:	ed83 991f 	vstr.16	s18, [r3, #62]	@ 0x3e
341815c2:	edc3 293e 	vstr.16	s5, [r3, #124]	@ 0x7c
341815c6:	edc3 893f 	vstr.16	s17, [r3, #126]	@ 0x7e
341815ca:	ed83 692e 	vstr.16	s12, [r3, #92]	@ 0x5c
341815ce:	ed83 392f 	vstr.16	s6, [r3, #94]	@ 0x5e
341815d2:	edc3 395e 	vstr.16	s7, [r3, #188]	@ 0xbc
341815d6:	ed83 895f 	vstr.16	s16, [r3, #190]	@ 0xbe
341815da:	edc3 f96e 	vstr.16	s31, [r3, #220]	@ 0xdc
341815de:	ed83 496f 	vstr.16	s8, [r3, #222]	@ 0xde
341815e2:	ed83 094e 	vstr.16	s0, [r3, #156]	@ 0x9c
341815e6:	edc3 494f 	vstr.16	s9, [r3, #158]	@ 0x9e
341815ea:	3010      	adds	r0, #16
341815ec:	3430      	adds	r4, #48	@ 0x30
341815ee:	f00f c923 	le	lr, 341813ac <run_translib+0x234>
341815f2:	f507 7780 	add.w	r7, r7, #256	@ 0x100
341815f6:	f5b7 6f02 	cmp.w	r7, #2080	@ 0x820
341815fa:	f47f aec2 	bne.w	34181382 <run_translib+0x20a>
341815fe:	f04f 0e40 	mov.w	lr, #64	@ 0x40
34181602:	f04e e001 	dls	lr, lr
34181606:	4b75      	ldr	r3, [pc, #468]	@ (341817dc <run_translib+0x664>)
34181608:	4975      	ldr	r1, [pc, #468]	@ (341817e0 <run_translib+0x668>)
3418160a:	4a76      	ldr	r2, [pc, #472]	@ (341817e4 <run_translib+0x66c>)
3418160c:	ed53 4909 	vldr.16	s9, [r3, #-18]	@ 0xffffffee
34181610:	e9d1 6500 	ldrd	r6, r5, [r1]
34181614:	e9d1 4002 	ldrd	r4, r0, [r1, #8]
34181618:	ed53 190d 	vldr.16	s3, [r3, #-26]	@ 0xffffffe6
3418161c:	ed53 5905 	vldr.16	s11, [r3, #-10]
34181620:	ed13 0901 	vldr.16	s0, [r3, #-2]
34181624:	ed13 590b 	vldr.16	s10, [r3, #-22]	@ 0xffffffea
34181628:	ed53 390f 	vldr.16	s7, [r3, #-30]	@ 0xffffffe2
3418162c:	ed13 490a 	vldr.16	s8, [r3, #-20]	@ 0xffffffec
34181630:	ed13 7906 	vldr.16	s14, [r3, #-12]
34181634:	ed13 1908 	vldr.16	s2, [r3, #-16]
34181638:	ed53 690e 	vldr.16	s13, [r3, #-28]	@ 0xffffffe4
3418163c:	ed13 6902 	vldr.16	s12, [r3, #-4]
34181640:	ee31 89a4 	vadd.f16	s16, s3, s9
34181644:	ee71 19e4 	vsub.f16	s3, s3, s9
34181648:	ed53 4910 	vldr.16	s9, [r3, #-32]	@ 0xffffffe0
3418164c:	ed13 9903 	vldr.16	s18, [r3, #-6]
34181650:	ed13 3907 	vldr.16	s6, [r3, #-14]
34181654:	ee35 a980 	vadd.f16	s20, s11, s0
34181658:	ed53 290c 	vldr.16	s5, [r3, #-24]	@ 0xffffffe8
3418165c:	ed13 2904 	vldr.16	s4, [r3, #-8]
34181660:	ee76 8984 	vadd.f16	s17, s13, s8
34181664:	ee37 c906 	vadd.f16	s24, s14, s12
34181668:	ee76 69c4 	vsub.f16	s13, s13, s8
3418166c:	ee30 0965 	vsub.f16	s0, s0, s11
34181670:	ee36 6947 	vsub.f16	s12, s12, s14
34181674:	ee73 5985 	vadd.f16	s11, s7, s10
34181678:	ee34 7981 	vadd.f16	s14, s9, s2
3418167c:	ee33 49c5 	vsub.f16	s8, s7, s10
34181680:	ee74 49c1 	vsub.f16	s9, s9, s2
34181684:	ee72 b982 	vadd.f16	s23, s5, s4
34181688:	ee35 1949 	vsub.f16	s2, s10, s18
3418168c:	ee32 2962 	vsub.f16	s4, s4, s5
34181690:	ee79 0945 	vsub.f16	s1, s18, s10
34181694:	ee73 29c3 	vsub.f16	s5, s7, s6
34181698:	ee7a 3948 	vsub.f16	s7, s20, s16
3418169c:	ee36 b986 	vadd.f16	s22, s13, s12
341816a0:	ee75 5983 	vadd.f16	s11, s11, s6
341816a4:	ee34 4903 	vadd.f16	s8, s8, s6
341816a8:	eeb0 3a64 	vmov.f32	s6, s9
341816ac:	ee36 6966 	vsub.f16	s12, s12, s13
341816b0:	eee7 09a3 	vfma.f16	s1, s15, s7
341816b4:	eea7 19a3 	vfma.f16	s2, s15, s7
341816b8:	ee38 890a 	vadd.f16	s16, s16, s20
341816bc:	ee7c a968 	vsub.f16	s21, s24, s17
341816c0:	ee31 a980 	vadd.f16	s20, s3, s0
341816c4:	eef0 3a42 	vmov.f32	s7, s4
341816c8:	ee30 0961 	vsub.f16	s0, s0, s3
341816cc:	eef0 6a62 	vmov.f32	s13, s5
341816d0:	eef0 1a62 	vmov.f32	s3, s5
341816d4:	ee37 592b 	vadd.f16	s10, s14, s23
341816d8:	ee75 5989 	vadd.f16	s11, s11, s18
341816dc:	ee78 898c 	vadd.f16	s17, s17, s24
341816e0:	ee37 796b 	vsub.f16	s14, s14, s23
341816e4:	eea7 398b 	vfma.f16	s6, s15, s22
341816e8:	eeeb 4929 	vfma.f16	s9, s22, s19
341816ec:	eee7 198a 	vfma.f16	s3, s15, s20
341816f0:	ee34 4949 	vsub.f16	s8, s8, s18
341816f4:	eeea 6929 	vfma.f16	s13, s20, s19
341816f8:	eee7 39aa 	vfma.f16	s7, s15, s21
341816fc:	ee97 29aa 	vfnms.f16	s4, s15, s21
34181700:	b2b7      	uxth	r7, r6
34181702:	eb02 0a87 	add.w	sl, r2, r7, lsl #2
34181706:	ee30 9907 	vadd.f16	s18, s0, s14
3418170a:	4657      	mov	r7, sl
3418170c:	ee35 a928 	vadd.f16	s20, s10, s17
34181710:	ee37 7940 	vsub.f16	s14, s14, s0
34181714:	ee33 0920 	vadd.f16	s0, s6, s1
34181718:	ee33 3960 	vsub.f16	s6, s6, s1
3418171c:	ee74 0981 	vadd.f16	s1, s9, s2
34181720:	ee74 49c1 	vsub.f16	s9, s9, s2
34181724:	ee35 1988 	vadd.f16	s2, s11, s16
34181728:	ee71 29e3 	vsub.f16	s5, s3, s7
3418172c:	ee35 5968 	vsub.f16	s10, s10, s17
34181730:	ee73 39a1 	vadd.f16	s7, s7, s3
34181734:	ee75 59c8 	vsub.f16	s11, s11, s16
34181738:	ee74 1946 	vsub.f16	s3, s8, s12
3418173c:	ee34 4906 	vadd.f16	s8, s8, s12
34181740:	ee32 6926 	vadd.f16	s12, s4, s13
34181744:	ee76 69c2 	vsub.f16	s13, s13, s4
34181748:	fa1f f884 	uxth.w	r8, r4
3418174c:	fa1f fc80 	uxth.w	ip, r0
34181750:	0c00      	lsrs	r0, r0, #16
34181752:	9001      	str	r0, [sp, #4]
34181754:	0c24      	lsrs	r4, r4, #16
34181756:	eb02 0088 	add.w	r0, r2, r8, lsl #2
3418175a:	9002      	str	r0, [sp, #8]
3418175c:	eb02 0084 	add.w	r0, r2, r4, lsl #2
34181760:	9003      	str	r0, [sp, #12]
34181762:	9801      	ldr	r0, [sp, #4]
34181764:	fa1f f985 	uxth.w	r9, r5
34181768:	0c36      	lsrs	r6, r6, #16
3418176a:	0c2d      	lsrs	r5, r5, #16
3418176c:	ed8a a900 	vstr.16	s20, [sl]
34181770:	eb02 0b86 	add.w	fp, r2, r6, lsl #2
34181774:	ed87 1901 	vstr.16	s2, [r7, #2]
34181778:	eb02 0a89 	add.w	sl, r2, r9, lsl #2
3418177c:	eb02 0685 	add.w	r6, r2, r5, lsl #2
34181780:	eb02 078c 	add.w	r7, r2, ip, lsl #2
34181784:	eb02 0980 	add.w	r9, r2, r0, lsl #2
34181788:	eb02 0588 	add.w	r5, r2, r8, lsl #2
3418178c:	eb02 0484 	add.w	r4, r2, r4, lsl #2
34181790:	ed8b 3900 	vstr.16	s6, [fp]
34181794:	edcb 3901 	vstr.16	s7, [fp, #2]
34181798:	3320      	adds	r3, #32
3418179a:	ed8a 7900 	vstr.16	s14, [sl]
3418179e:	ed8a 4901 	vstr.16	s8, [sl, #2]
341817a2:	3110      	adds	r1, #16
341817a4:	edc6 4900 	vstr.16	s9, [r6]
341817a8:	ed86 6901 	vstr.16	s12, [r6, #2]
341817ac:	ed85 5900 	vstr.16	s10, [r5]
341817b0:	edc5 5901 	vstr.16	s11, [r5, #2]
341817b4:	edc4 0900 	vstr.16	s1, [r4]
341817b8:	edc4 6901 	vstr.16	s13, [r4, #2]
341817bc:	ed87 9900 	vstr.16	s18, [r7]
341817c0:	edc7 1901 	vstr.16	s3, [r7, #2]
341817c4:	ed89 0900 	vstr.16	s0, [r9]
341817c8:	edc9 2901 	vstr.16	s5, [r9, #2]
341817cc:	f00f c0e3 	le	lr, 3418160c <run_translib+0x494>
341817d0:	b005      	add	sp, #20
341817d2:	ecbd 8b10 	vpop	{d8-d15}
341817d6:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341817da:	bf00      	nop
341817dc:	341c7ee0 	.word	0x341c7ee0
341817e0:	341c0804 	.word	0x341c0804
341817e4:	341c76c0 	.word	0x341c76c0

341817e8 <out>:
341817e8:	4b09      	ldr	r3, [pc, #36]	@ (34181810 <out+0x28>)
341817ea:	681b      	ldr	r3, [r3, #0]
341817ec:	b173      	cbz	r3, 3418180c <out+0x24>
341817ee:	4b09      	ldr	r3, [pc, #36]	@ (34181814 <out+0x2c>)
341817f0:	0842      	lsrs	r2, r0, #1
341817f2:	eb03 0182 	add.w	r1, r3, r2, lsl #2
341817f6:	ed91 0900 	vldr.16	s0, [r1]
341817fa:	edd1 7901 	vldr.16	s15, [r1, #2]
341817fe:	f010 0f01 	tst.w	r0, #1
34181802:	fe00 0927 	vseleq.f16	s0, s0, s15
34181806:	eeb2 0a40 	vcvtb.f32.f16	s0, s0
3418180a:	4770      	bx	lr
3418180c:	4b02      	ldr	r3, [pc, #8]	@ (34181818 <out+0x30>)
3418180e:	e7ef      	b.n	341817f0 <out+0x8>
34181810:	341c7694 	.word	0x341c7694
34181814:	341c7ec0 	.word	0x341c7ec0
34181818:	341c76c0 	.word	0x341c76c0

3418181c <run_cmsis>:
3418181c:	2301      	movs	r3, #1
3418181e:	b410      	push	{r4}
34181820:	4c04      	ldr	r4, [pc, #16]	@ (34181834 <run_cmsis+0x18>)
34181822:	2200      	movs	r2, #0
34181824:	6023      	str	r3, [r4, #0]
34181826:	4904      	ldr	r1, [pc, #16]	@ (34181838 <run_cmsis+0x1c>)
34181828:	4804      	ldr	r0, [pc, #16]	@ (3418183c <run_cmsis+0x20>)
3418182a:	f85d 4b04 	ldr.w	r4, [sp], #4
3418182e:	f007 bd45 	b.w	341892bc <arm_cfft_f16>
34181832:	bf00      	nop
34181834:	341c7694 	.word	0x341c7694
34181838:	341c7ec0 	.word	0x341c7ec0
3418183c:	341c7698 	.word	0x341c7698

34181840 <prepare>:
34181840:	b508      	push	{r3, lr}
34181842:	f44f 6200 	mov.w	r2, #2048	@ 0x800
34181846:	4904      	ldr	r1, [pc, #16]	@ (34181858 <prepare+0x18>)
34181848:	4804      	ldr	r0, [pc, #16]	@ (3418185c <prepare+0x1c>)
3418184a:	f009 f8f6 	bl	3418aa3a <memcpy>
3418184e:	e8bd 4008 	ldmia.w	sp!, {r3, lr}
34181852:	4803      	ldr	r0, [pc, #12]	@ (34181860 <prepare+0x20>)
34181854:	f008 b9b4 	b.w	34189bc0 <arm_cfft_init_512_f16>
34181858:	341c0000 	.word	0x341c0000
3418185c:	341c7ec0 	.word	0x341c7ec0
34181860:	341c7698 	.word	0x341c7698

34181864 <run_translib>:
34181864:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181868:	f04f 0e40 	mov.w	lr, #64	@ 0x40
3418186c:	f8df b204 	ldr.w	fp, [pc, #516]	@ 34181a74 <run_translib+0x210>
34181870:	ed2d 8b10 	vpush	{d8-d15}
34181874:	2100      	movs	r1, #0
34181876:	46d8      	mov	r8, fp
34181878:	465f      	mov	r7, fp
3418187a:	465e      	mov	r6, fp
3418187c:	465d      	mov	r5, fp
3418187e:	465c      	mov	r4, fp
34181880:	46dc      	mov	ip, fp
34181882:	4658      	mov	r0, fp
34181884:	f04e e001 	dls	lr, lr
34181888:	4b75      	ldr	r3, [pc, #468]	@ (34181a60 <run_translib+0x1fc>)
3418188a:	4a76      	ldr	r2, [pc, #472]	@ (34181a64 <run_translib+0x200>)
3418188c:	edd3 7a00 	vldr	s15, [r3]
34181890:	4b75      	ldr	r3, [pc, #468]	@ (34181a68 <run_translib+0x204>)
34181892:	b083      	sub	sp, #12
34181894:	6011      	str	r1, [r2, #0]
34181896:	f503 61ff 	add.w	r1, r3, #2040	@ 0x7f8
3418189a:	f603 32f8 	addw	r2, r3, #3064	@ 0xbf8
3418189e:	ed92 7a00 	vldr	s14, [r2]
341818a2:	edd2 6a80 	vldr	s13, [r2, #512]	@ 0x200
341818a6:	ed91 3a00 	vldr	s6, [r1]
341818aa:	edd1 5a80 	vldr	s11, [r1, #512]	@ 0x200
341818ae:	edd3 3afe 	vldr	s7, [r3, #1016]	@ 0x3f8
341818b2:	ed13 1a02 	vldr	s2, [r3, #-8]
341818b6:	f503 69bf 	add.w	r9, r3, #1528	@ 0x5f8
341818ba:	ed93 6a7e 	vldr	s12, [r3, #504]	@ 0x1f8
341818be:	ee35 5aa6 	vadd.f32	s10, s11, s13
341818c2:	ee71 2a03 	vadd.f32	s5, s2, s6
341818c6:	ee76 6ae5 	vsub.f32	s13, s13, s11
341818ca:	ee73 5a87 	vadd.f32	s11, s7, s14
341818ce:	ee37 7a63 	vsub.f32	s14, s14, s7
341818d2:	edd9 3a00 	vldr	s7, [r9]
341818d6:	ee35 8aa2 	vadd.f32	s16, s11, s5
341818da:	ee31 1a43 	vsub.f32	s2, s2, s6
341818de:	ee72 2ae5 	vsub.f32	s5, s5, s11
341818e2:	ed9f 3a62 	vldr	s6, [pc, #392]	@ 34181a6c <run_translib+0x208>
341818e6:	ee76 5a23 	vadd.f32	s11, s12, s7
341818ea:	ee36 6a63 	vsub.f32	s12, s12, s7
341818ee:	ed03 3a01 	vstr	s6, [r3, #-4]
341818f2:	ee75 3a65 	vsub.f32	s7, s10, s11
341818f6:	ee36 3a26 	vadd.f32	s6, s12, s13
341818fa:	ed9c 0a01 	vldr	s0, [ip, #4]
341818fe:	edd7 1a01 	vldr	s3, [r7, #4]
34181902:	ee78 0a65 	vsub.f32	s1, s16, s11
34181906:	eef0 8a41 	vmov.f32	s17, s2
3418190a:	ee75 5a88 	vadd.f32	s11, s11, s16
3418190e:	eeb0 8a47 	vmov.f32	s16, s14
34181912:	ee76 6ac6 	vsub.f32	s13, s13, s12
34181916:	eee3 8a27 	vfma.f32	s17, s6, s15
3418191a:	eea3 1a67 	vfms.f32	s2, s6, s15
3418191e:	edd4 4a01 	vldr	s9, [r4, #4]
34181922:	ed96 ea01 	vldr	s28, [r6, #4]
34181926:	ed98 2a01 	vldr	s4, [r8, #4]
3418192a:	eddc ca00 	vldr	s25, [ip]
3418192e:	ed97 ca00 	vldr	s24, [r7]
34181932:	eea7 8aa3 	vfma.f32	s16, s15, s7
34181936:	ee62 da80 	vmul.f32	s27, s5, s0
3418193a:	ee62 9aa1 	vmul.f32	s19, s5, s3
3418193e:	ee97 7aa3 	vfnms.f32	s14, s15, s7
34181942:	ed90 4a01 	vldr	s8, [r0, #4]
34181946:	edd4 aa00 	vldr	s21, [r4]
3418194a:	ed96 aa00 	vldr	s20, [r6]
3418194e:	ee70 0ac5 	vsub.f32	s1, s1, s10
34181952:	ee35 3a85 	vadd.f32	s6, s11, s10
34181956:	ee20 0a66 	vnmul.f32	s0, s0, s13
3418195a:	ee66 1aa1 	vmul.f32	s3, s13, s3
3418195e:	eee6 daac 	vfma.f32	s27, s13, s25
34181962:	eee6 9acc 	vfms.f32	s19, s13, s24
34181966:	ee21 5a24 	vmul.f32	s10, s2, s9
3418196a:	ee68 6a02 	vmul.f32	s13, s16, s4
3418196e:	ee21 6a0e 	vmul.f32	s12, s2, s28
34181972:	ee28 2a82 	vmul.f32	s4, s17, s4
34181976:	edd0 ba00 	vldr	s23, [r0]
3418197a:	ed98 9a00 	vldr	s18, [r8]
3418197e:	ed95 ba00 	vldr	s22, [r5]
34181982:	ed95 da01 	vldr	s26, [r5, #4]
34181986:	ee64 3a48 	vnmul.f32	s7, s8, s16
3418198a:	ee64 4ac7 	vnmul.f32	s9, s9, s14
3418198e:	ee67 5a0e 	vmul.f32	s11, s14, s28
34181992:	eea7 5a2a 	vfma.f32	s10, s14, s21
34181996:	eea7 6a4a 	vfms.f32	s12, s14, s20
3418199a:	ee28 4a84 	vmul.f32	s8, s17, s8
3418199e:	eeb0 7a42 	vmov.f32	s14, s4
341819a2:	ee20 ba8b 	vmul.f32	s22, s1, s22
341819a6:	eea2 0aac 	vfma.f32	s0, s5, s25
341819aa:	ee60 0a8d 	vmul.f32	s1, s1, s26
341819ae:	eee2 1a8c 	vfma.f32	s3, s5, s24
341819b2:	eee8 3aab 	vfma.f32	s7, s17, s23
341819b6:	eea8 4a2b 	vfma.f32	s8, s16, s23
341819ba:	eee1 4a2a 	vfma.f32	s9, s2, s21
341819be:	eee1 5a0a 	vfma.f32	s11, s2, s20
341819c2:	eee8 6a89 	vfma.f32	s13, s17, s18
341819c6:	eea8 7a49 	vfms.f32	s14, s16, s18
341819ca:	f203 5afc 	addw	sl, r3, #1532	@ 0x5fc
341819ce:	3108      	adds	r1, #8
341819d0:	3208      	adds	r2, #8
341819d2:	3308      	adds	r3, #8
341819d4:	ed03 3a04 	vstr	s6, [r3, #-16]
341819d8:	edc3 dafd 	vstr	s27, [r3, #1012]	@ 0x3f4
341819dc:	ed83 0afc 	vstr	s0, [r3, #1008]	@ 0x3f0
341819e0:	edc3 3a7c 	vstr	s7, [r3, #496]	@ 0x1f0
341819e4:	ed83 4a7d 	vstr	s8, [r3, #500]	@ 0x1f4
341819e8:	3008      	adds	r0, #8
341819ea:	edc9 4a00 	vstr	s9, [r9]
341819ee:	f10c 0c10 	add.w	ip, ip, #16
341819f2:	ed8a 5a00 	vstr	s10, [sl]
341819f6:	3418      	adds	r4, #24
341819f8:	ed01 ba02 	vstr	s22, [r1, #-8]
341819fc:	ed41 0a01 	vstr	s1, [r1, #-4]
34181a00:	3520      	adds	r5, #32
34181a02:	edc1 5a7e 	vstr	s11, [r1, #504]	@ 0x1f8
34181a06:	3628      	adds	r6, #40	@ 0x28
34181a08:	ed81 6a7f 	vstr	s12, [r1, #508]	@ 0x1fc
34181a0c:	3730      	adds	r7, #48	@ 0x30
34181a0e:	ed42 1a02 	vstr	s3, [r2, #-8]
34181a12:	ed42 9a01 	vstr	s19, [r2, #-4]
34181a16:	edc2 6a7e 	vstr	s13, [r2, #504]	@ 0x1f8
34181a1a:	ed82 7a7f 	vstr	s14, [r2, #508]	@ 0x1fc
34181a1e:	f108 0838 	add.w	r8, r8, #56	@ 0x38
34181a22:	f00f c0c5 	le	lr, 3418189e <run_translib+0x3a>
34181a26:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34181a2a:	eef1 ea67 	vneg.f32	s29, s15
34181a2e:	4b10      	ldr	r3, [pc, #64]	@ (34181a70 <run_translib+0x20c>)
34181a30:	f50b 7800 	add.w	r8, fp, #512	@ 0x200
34181a34:	f1a3 0940 	sub.w	r9, r3, #64	@ 0x40
34181a38:	eba8 0e0b 	sub.w	lr, r8, fp
34181a3c:	f1ae 0e40 	sub.w	lr, lr, #64	@ 0x40
34181a40:	ea4f 1e9e 	mov.w	lr, lr, lsr #6
34181a44:	f10e 0e01 	add.w	lr, lr, #1
34181a48:	465f      	mov	r7, fp
34181a4a:	465e      	mov	r6, fp
34181a4c:	465d      	mov	r5, fp
34181a4e:	465c      	mov	r4, fp
34181a50:	4658      	mov	r0, fp
34181a52:	4659      	mov	r1, fp
34181a54:	465a      	mov	r2, fp
34181a56:	f04e e001 	dls	lr, lr
34181a5a:	eb09 030c 	add.w	r3, r9, ip
34181a5e:	e00b      	b.n	34181a78 <run_translib+0x214>
34181a60:	341c2404 	.word	0x341c2404
34181a64:	341c86c0 	.word	0x341c86c0
34181a68:	341c96f8 	.word	0x341c96f8
34181a6c:	00000000 	.word	0x00000000
34181a70:	341c96f0 	.word	0x341c96f0
34181a74:	341c2808 	.word	0x341c2808
34181a78:	edd3 3a21 	vldr	s7, [r3, #132]	@ 0x84
34181a7c:	edd3 2a41 	vldr	s5, [r3, #260]	@ 0x104
34181a80:	ed93 8a01 	vldr	s16, [r3, #4]
34181a84:	edd3 0a30 	vldr	s1, [r3, #192]	@ 0xc0
34181a88:	ed93 1a50 	vldr	s2, [r3, #320]	@ 0x140
34181a8c:	edd3 5a31 	vldr	s11, [r3, #196]	@ 0xc4
34181a90:	ed93 6a51 	vldr	s12, [r3, #324]	@ 0x144
34181a94:	ed93 2a20 	vldr	s4, [r3, #128]	@ 0x80
34181a98:	edd3 1a40 	vldr	s3, [r3, #256]	@ 0x100
34181a9c:	edd3 4a10 	vldr	s9, [r3, #64]	@ 0x40
34181aa0:	ed93 4a70 	vldr	s8, [r3, #448]	@ 0x1c0
34181aa4:	ed93 5a11 	vldr	s10, [r3, #68]	@ 0x44
34181aa8:	edd3 8a71 	vldr	s17, [r3, #452]	@ 0x1c4
34181aac:	edd3 6a00 	vldr	s13, [r3]
34181ab0:	ed93 7a60 	vldr	s14, [r3, #384]	@ 0x180
34181ab4:	ed93 3a61 	vldr	s6, [r3, #388]	@ 0x184
34181ab8:	ee31 ba04 	vadd.f32	s22, s2, s8
34181abc:	ee74 9aa0 	vadd.f32	s19, s9, s1
34181ac0:	ee34 4a41 	vsub.f32	s8, s8, s2
34181ac4:	ee74 4ae0 	vsub.f32	s9, s9, s1
34181ac8:	ee36 1a28 	vadd.f32	s2, s12, s17
34181acc:	ee35 0a25 	vadd.f32	s0, s10, s11
34181ad0:	ee78 8ac6 	vsub.f32	s17, s17, s12
34181ad4:	ee35 5a65 	vsub.f32	s10, s10, s11
34181ad8:	ee78 0a23 	vadd.f32	s1, s16, s7
34181adc:	ee76 5aa1 	vadd.f32	s11, s13, s3
34181ae0:	ee38 6a63 	vsub.f32	s12, s16, s7
34181ae4:	ee76 6ae1 	vsub.f32	s13, s13, s3
34181ae8:	ee38 8a62 	vsub.f32	s16, s16, s5
34181aec:	ee72 1a07 	vadd.f32	s3, s4, s14
34181af0:	ee37 7a42 	vsub.f32	s14, s14, s4
34181af4:	ee34 aa64 	vsub.f32	s20, s8, s9
34181af8:	ee34 2a84 	vadd.f32	s4, s9, s8
34181afc:	ee75 baa1 	vadd.f32	s23, s11, s3
34181b00:	ee31 4a40 	vsub.f32	s8, s2, s0
34181b04:	ee75 4a28 	vadd.f32	s9, s10, s17
34181b08:	ee30 0a01 	vadd.f32	s0, s0, s2
34181b0c:	ee73 aac3 	vsub.f32	s21, s7, s6
34181b10:	ee33 9a63 	vsub.f32	s18, s6, s7
34181b14:	ee75 5ae1 	vsub.f32	s11, s11, s3
34181b18:	ee7b 3a69 	vsub.f32	s7, s22, s19
34181b1c:	ee70 0aa2 	vadd.f32	s1, s1, s5
34181b20:	eef0 1a47 	vmov.f32	s3, s14
34181b24:	eeb0 1a66 	vmov.f32	s2, s13
34181b28:	eeb0 ca48 	vmov.f32	s24, s16
34181b2c:	ee79 9a8b 	vadd.f32	s19, s19, s22
34181b30:	ee78 8ac5 	vsub.f32	s17, s17, s10
34181b34:	eea7 9a84 	vfma.f32	s18, s15, s8
34181b38:	eee7 aa84 	vfma.f32	s21, s15, s8
34181b3c:	eea7 caa4 	vfma.f32	s24, s15, s9
34181b40:	eeae 8aa4 	vfma.f32	s16, s29, s9
34181b44:	eee7 1aa3 	vfma.f32	s3, s15, s7
34181b48:	eea7 1a82 	vfma.f32	s2, s15, s4
34181b4c:	eee2 6a2e 	vfma.f32	s13, s4, s29
34181b50:	ee97 7aa3 	vfnms.f32	s14, s15, s7
34181b54:	ee70 0a83 	vadd.f32	s1, s1, s6
34181b58:	ee36 6a22 	vadd.f32	s12, s12, s5
34181b5c:	30c0      	adds	r0, #192	@ 0xc0
34181b5e:	ee38 baa5 	vadd.f32	s22, s17, s11
34181b62:	ee3b eae9 	vsub.f32	s28, s23, s19
34181b66:	ee75 5ae8 	vsub.f32	s11, s11, s17
34181b6a:	ee76 caaa 	vadd.f32	s25, s13, s21
34181b6e:	ee7b 8aa9 	vadd.f32	s17, s23, s19
34181b72:	ee76 6aea 	vsub.f32	s13, s13, s21
34181b76:	ee71 9a09 	vadd.f32	s19, s2, s18
34181b7a:	ee70 dac0 	vsub.f32	s27, s1, s0
34181b7e:	ee31 1a49 	vsub.f32	s2, s2, s18
34181b82:	ee36 6a43 	vsub.f32	s12, s12, s6
34181b86:	ee3c 9a61 	vsub.f32	s18, s24, s3
34181b8a:	ed10 3a2f 	vldr	s6, [r0, #-188]	@ 0xffffff44
34181b8e:	ee71 1a8c 	vadd.f32	s3, s3, s24
34181b92:	ee70 0a80 	vadd.f32	s1, s1, s0
34181b96:	ee38 ca47 	vsub.f32	s24, s16, s14
34181b9a:	ee37 7a08 	vadd.f32	s14, s14, s16
34181b9e:	ee76 aa4a 	vsub.f32	s21, s12, s20
34181ba2:	edd1 2a01 	vldr	s5, [r1, #4]
34181ba6:	ee36 6a0a 	vadd.f32	s12, s12, s20
34181baa:	edc3 0a01 	vstr	s1, [r3, #4]
34181bae:	ee63 0a47 	vnmul.f32	s1, s6, s14
34181bb2:	ee26 3a83 	vmul.f32	s6, s13, s6
34181bb6:	edd4 3a01 	vldr	s7, [r4, #4]
34181bba:	ed95 4a01 	vldr	s8, [r5, #4]
34181bbe:	edd6 4a01 	vldr	s9, [r6, #4]
34181bc2:	ed97 5a01 	vldr	s10, [r7, #4]
34181bc6:	ed94 da00 	vldr	s26, [r4]
34181bca:	edd5 ba00 	vldr	s23, [r5]
34181bce:	ed96 aa00 	vldr	s20, [r6]
34181bd2:	ee22 0ac6 	vnmul.f32	s0, s5, s12
34181bd6:	ed92 2a01 	vldr	s4, [r2, #4]
34181bda:	edd2 fa00 	vldr	s31, [r2]
34181bde:	ed91 fa00 	vldr	s30, [r1]
34181be2:	ee65 2aa2 	vmul.f32	s5, s11, s5
34181be6:	edc3 8a00 	vstr	s17, [r3]
34181bea:	ed8d 3a01 	vstr	s6, [sp, #4]
34181bee:	edd7 8a00 	vldr	s17, [r7]
34181bf2:	ed10 3a30 	vldr	s6, [r0, #-192]	@ 0xffffff40
34181bf6:	ee22 8a61 	vnmul.f32	s16, s4, s3
34181bfa:	eee6 0a83 	vfma.f32	s1, s13, s6
34181bfe:	ee21 2a02 	vmul.f32	s4, s2, s4
34181c02:	eea5 0a8f 	vfma.f32	s0, s11, s30
34181c06:	eee6 2a0f 	vfma.f32	s5, s12, s30
34181c0a:	eef0 5a43 	vmov.f32	s11, s6
34181c0e:	ee25 6a49 	vnmul.f32	s12, s10, s18
34181c12:	ed9d 3a01 	vldr	s6, [sp, #4]
34181c16:	eea1 8a2f 	vfma.f32	s16, s2, s31
34181c1a:	eea1 2aaf 	vfma.f32	s4, s3, s31
34181c1e:	ee23 1aed 	vnmul.f32	s2, s7, s27
34181c22:	ee64 1a4c 	vnmul.f32	s3, s8, s24
34181c26:	ee64 6aea 	vnmul.f32	s13, s9, s21
34181c2a:	eea7 3a25 	vfma.f32	s6, s14, s11
34181c2e:	ee6e 3a23 	vmul.f32	s7, s28, s7
34181c32:	ee2c 4a84 	vmul.f32	s8, s25, s8
34181c36:	ee6b 4a24 	vmul.f32	s9, s22, s9
34181c3a:	ee29 5a85 	vmul.f32	s10, s19, s10
34181c3e:	eeb0 7a46 	vmov.f32	s14, s12
34181c42:	eeae 1a0d 	vfma.f32	s2, s28, s26
34181c46:	eeed 3a8d 	vfma.f32	s7, s27, s26
34181c4a:	eeec 1aab 	vfma.f32	s3, s25, s23
34181c4e:	eeac 4a2b 	vfma.f32	s8, s24, s23
34181c52:	eeeb 6a0a 	vfma.f32	s13, s22, s20
34181c56:	eeea 4a8a 	vfma.f32	s9, s21, s20
34181c5a:	eea9 7aa8 	vfma.f32	s14, s19, s17
34181c5e:	eea9 5a28 	vfma.f32	s10, s18, s17
34181c62:	3308      	adds	r3, #8
34181c64:	3240      	adds	r2, #64	@ 0x40
34181c66:	3180      	adds	r1, #128	@ 0x80
34181c68:	f504 7480 	add.w	r4, r4, #256	@ 0x100
34181c6c:	f505 75a0 	add.w	r5, r5, #320	@ 0x140
34181c70:	f506 76c0 	add.w	r6, r6, #384	@ 0x180
34181c74:	f507 77e0 	add.w	r7, r7, #448	@ 0x1c0
34181c78:	ed83 8a0e 	vstr	s16, [r3, #56]	@ 0x38
34181c7c:	ed83 2a0f 	vstr	s4, [r3, #60]	@ 0x3c
34181c80:	ed83 0a1e 	vstr	s0, [r3, #120]	@ 0x78
34181c84:	edc3 2a1f 	vstr	s5, [r3, #124]	@ 0x7c
34181c88:	edc3 0a2e 	vstr	s1, [r3, #184]	@ 0xb8
34181c8c:	ed83 3a2f 	vstr	s6, [r3, #188]	@ 0xbc
34181c90:	ed83 1a3e 	vstr	s2, [r3, #248]	@ 0xf8
34181c94:	edc3 3a3f 	vstr	s7, [r3, #252]	@ 0xfc
34181c98:	edc3 1a4e 	vstr	s3, [r3, #312]	@ 0x138
34181c9c:	ed83 4a4f 	vstr	s8, [r3, #316]	@ 0x13c
34181ca0:	edc3 6a5e 	vstr	s13, [r3, #376]	@ 0x178
34181ca4:	edc3 4a5f 	vstr	s9, [r3, #380]	@ 0x17c
34181ca8:	ed83 7a6e 	vstr	s14, [r3, #440]	@ 0x1b8
34181cac:	ed83 5a6f 	vstr	s10, [r3, #444]	@ 0x1bc
34181cb0:	f00f c11f 	le	lr, 34181a78 <run_translib+0x214>
34181cb4:	f50c 7c00 	add.w	ip, ip, #512	@ 0x200
34181cb8:	f5bc 5f82 	cmp.w	ip, #4160	@ 0x1040
34181cbc:	f47f aebc 	bne.w	34181a38 <run_translib+0x1d4>
34181cc0:	f04f 0e40 	mov.w	lr, #64	@ 0x40
34181cc4:	f04e e001 	dls	lr, lr
34181cc8:	4b70      	ldr	r3, [pc, #448]	@ (34181e8c <run_translib+0x628>)
34181cca:	4f71      	ldr	r7, [pc, #452]	@ (34181e90 <run_translib+0x62c>)
34181ccc:	4c71      	ldr	r4, [pc, #452]	@ (34181e94 <run_translib+0x630>)
34181cce:	ed13 2a0b 	vldr	s4, [r3, #-44]	@ 0xffffffd4
34181cd2:	e9d7 6500 	ldrd	r6, r5, [r7]
34181cd6:	e9d7 0202 	ldrd	r0, r2, [r7, #8]
34181cda:	ed13 7a0f 	vldr	s14, [r3, #-60]	@ 0xffffffc4
34181cde:	ed13 8a0a 	vldr	s16, [r3, #-40]	@ 0xffffffd8
34181ce2:	ed13 1a06 	vldr	s2, [r3, #-24]	@ 0xffffffe8
34181ce6:	ed13 5a09 	vldr	s10, [r3, #-36]	@ 0xffffffdc
34181cea:	ed53 6a05 	vldr	s13, [r3, #-20]	@ 0xffffffec
34181cee:	ed13 6a0e 	vldr	s12, [r3, #-56]	@ 0xffffffc8
34181cf2:	ed53 5a02 	vldr	s11, [r3, #-8]
34181cf6:	ed53 3a0d 	vldr	s7, [r3, #-52]	@ 0xffffffcc
34181cfa:	ed13 0a01 	vldr	s0, [r3, #-4]
34181cfe:	ed53 0a03 	vldr	s1, [r3, #-12]
34181d02:	ed53 4a07 	vldr	s9, [r3, #-28]	@ 0xffffffe4
34181d06:	ed53 2a0c 	vldr	s5, [r3, #-48]	@ 0xffffffd0
34181d0a:	ed13 3a08 	vldr	s6, [r3, #-32]	@ 0xffffffe0
34181d0e:	ee31 9a25 	vadd.f32	s18, s2, s11
34181d12:	ed13 4a10 	vldr	s8, [r3, #-64]	@ 0xffffffc0
34181d16:	ed53 1a04 	vldr	s3, [r3, #-16]
34181d1a:	ee76 8a08 	vadd.f32	s17, s12, s16
34181d1e:	ee76 aa80 	vadd.f32	s21, s13, s0
34181d22:	ee36 6a48 	vsub.f32	s12, s12, s16
34181d26:	ee75 5ac1 	vsub.f32	s11, s11, s2
34181d2a:	ee33 8a85 	vadd.f32	s16, s7, s10
34181d2e:	ee30 0a66 	vsub.f32	s0, s0, s13
34181d32:	ee73 3ac5 	vsub.f32	s7, s7, s10
34181d36:	ee77 6a42 	vsub.f32	s13, s14, s4
34181d3a:	ee37 5a02 	vadd.f32	s10, s14, s4
34181d3e:	ee37 1a64 	vsub.f32	s2, s14, s9
34181d42:	ee36 aa25 	vadd.f32	s20, s12, s11
34181d46:	ee34 7a03 	vadd.f32	s14, s8, s6
34181d4a:	ee75 5ac6 	vsub.f32	s11, s11, s12
34181d4e:	ee34 4a43 	vsub.f32	s8, s8, s6
34181d52:	ee3a 6ac8 	vsub.f32	s12, s21, s16
34181d56:	ee32 3aa1 	vadd.f32	s6, s5, s3
34181d5a:	ee35 5a24 	vadd.f32	s10, s10, s9
34181d5e:	ee71 1ae2 	vsub.f32	s3, s3, s5
34181d62:	ee76 6aa4 	vadd.f32	s13, s13, s9
34181d66:	ee72 2a60 	vsub.f32	s5, s4, s1
34181d6a:	ee30 2ac2 	vsub.f32	s4, s1, s4
34181d6e:	ee79 9a68 	vsub.f32	s19, s18, s17
34181d72:	ee77 4a03 	vadd.f32	s9, s14, s6
34181d76:	ee78 8a89 	vadd.f32	s17, s17, s18
34181d7a:	eea7 2a86 	vfma.f32	s4, s15, s12
34181d7e:	ee33 9a80 	vadd.f32	s18, s7, s0
34181d82:	eee7 2a86 	vfma.f32	s5, s15, s12
34181d86:	ee30 0a63 	vsub.f32	s0, s0, s7
34181d8a:	ee37 7a43 	vsub.f32	s14, s14, s6
34181d8e:	ee35 5a20 	vadd.f32	s10, s10, s1
34181d92:	ee76 6ae0 	vsub.f32	s13, s13, s1
34181d96:	eef0 3a61 	vmov.f32	s7, s3
34181d9a:	eeb0 3a44 	vmov.f32	s6, s8
34181d9e:	eef0 0a41 	vmov.f32	s1, s2
34181da2:	eeb0 6a41 	vmov.f32	s12, s2
34181da6:	eee7 3aa9 	vfma.f32	s7, s15, s19
34181daa:	eed7 1aa9 	vfnms.f32	s3, s15, s19
34181dae:	eee7 0a89 	vfma.f32	s1, s15, s18
34181db2:	eea9 6a2e 	vfma.f32	s12, s18, s29
34181db6:	ee38 8a2a 	vadd.f32	s16, s16, s21
34181dba:	eea7 3a8a 	vfma.f32	s6, s15, s20
34181dbe:	eeaa 4a2e 	vfma.f32	s8, s20, s29
34181dc2:	ee74 9aa8 	vadd.f32	s19, s9, s17
34181dc6:	ee30 9a07 	vadd.f32	s18, s0, s14
34181dca:	ee33 1a02 	vadd.f32	s2, s6, s4
34181dce:	ee37 7a40 	vsub.f32	s14, s14, s0
34181dd2:	ee74 4ae8 	vsub.f32	s9, s9, s17
34181dd6:	ee34 0a22 	vadd.f32	s0, s8, s5
34181dda:	ee33 3a42 	vsub.f32	s6, s6, s4
34181dde:	ee34 4a62 	vsub.f32	s8, s8, s5
34181de2:	ee36 2ae5 	vsub.f32	s4, s13, s11
34181de6:	ee75 8a08 	vadd.f32	s17, s10, s16
34181dea:	ee70 2ae3 	vsub.f32	s5, s1, s7
34181dee:	ee76 6aa5 	vadd.f32	s13, s13, s11
34181df2:	ee73 3aa0 	vadd.f32	s7, s7, s1
34181df6:	ee71 5a86 	vadd.f32	s11, s3, s12
34181dfa:	ee35 5a48 	vsub.f32	s10, s10, s16
34181dfe:	ee36 6a61 	vsub.f32	s12, s12, s3
34181e02:	fa1f f986 	uxth.w	r9, r6
34181e06:	fa1f f885 	uxth.w	r8, r5
34181e0a:	fa1f fc80 	uxth.w	ip, r0
34181e0e:	b291      	uxth	r1, r2
34181e10:	0c36      	lsrs	r6, r6, #16
34181e12:	0c2d      	lsrs	r5, r5, #16
34181e14:	0c00      	lsrs	r0, r0, #16
34181e16:	0c12      	lsrs	r2, r2, #16
34181e18:	eb04 09c9 	add.w	r9, r4, r9, lsl #3
34181e1c:	eb04 06c6 	add.w	r6, r4, r6, lsl #3
34181e20:	eb04 08c8 	add.w	r8, r4, r8, lsl #3
34181e24:	eb04 05c5 	add.w	r5, r4, r5, lsl #3
34181e28:	eb04 0ccc 	add.w	ip, r4, ip, lsl #3
34181e2c:	eb04 00c0 	add.w	r0, r4, r0, lsl #3
34181e30:	eb04 01c1 	add.w	r1, r4, r1, lsl #3
34181e34:	eb04 02c2 	add.w	r2, r4, r2, lsl #3
34181e38:	edc9 9a00 	vstr	s19, [r9]
34181e3c:	edc9 8a01 	vstr	s17, [r9, #4]
34181e40:	3340      	adds	r3, #64	@ 0x40
34181e42:	ed86 3a00 	vstr	s6, [r6]
34181e46:	edc6 3a01 	vstr	s7, [r6, #4]
34181e4a:	3710      	adds	r7, #16
34181e4c:	ed88 7a00 	vstr	s14, [r8]
34181e50:	edc8 6a01 	vstr	s13, [r8, #4]
34181e54:	ed85 4a00 	vstr	s8, [r5]
34181e58:	edc5 5a01 	vstr	s11, [r5, #4]
34181e5c:	edcc 4a00 	vstr	s9, [ip]
34181e60:	ed8c 5a01 	vstr	s10, [ip, #4]
34181e64:	ed80 0a00 	vstr	s0, [r0]
34181e68:	ed80 6a01 	vstr	s12, [r0, #4]
34181e6c:	ed81 9a00 	vstr	s18, [r1]
34181e70:	ed81 2a01 	vstr	s4, [r1, #4]
34181e74:	ed82 1a00 	vstr	s2, [r2]
34181e78:	edc2 2a01 	vstr	s5, [r2, #4]
34181e7c:	f00f c8d9 	le	lr, 34181cce <run_translib+0x46a>
34181e80:	b003      	add	sp, #12
34181e82:	ecbd 8b10 	vpop	{d8-d15}
34181e86:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181e8a:	bf00      	nop
34181e8c:	341c9730 	.word	0x341c9730
34181e90:	341c2408 	.word	0x341c2408
34181e94:	341c86f0 	.word	0x341c86f0

34181e98 <out>:
34181e98:	4b08      	ldr	r3, [pc, #32]	@ (34181ebc <out+0x24>)
34181e9a:	681b      	ldr	r3, [r3, #0]
34181e9c:	b163      	cbz	r3, 34181eb8 <out+0x20>
34181e9e:	4b08      	ldr	r3, [pc, #32]	@ (34181ec0 <out+0x28>)
34181ea0:	0842      	lsrs	r2, r0, #1
34181ea2:	eb03 03c2 	add.w	r3, r3, r2, lsl #3
34181ea6:	ed93 0a00 	vldr	s0, [r3]
34181eaa:	edd3 7a01 	vldr	s15, [r3, #4]
34181eae:	f010 0f01 	tst.w	r0, #1
34181eb2:	fe00 0a27 	vseleq.f32	s0, s0, s15
34181eb6:	4770      	bx	lr
34181eb8:	4b02      	ldr	r3, [pc, #8]	@ (34181ec4 <out+0x2c>)
34181eba:	e7f1      	b.n	34181ea0 <out+0x8>
34181ebc:	341c86c0 	.word	0x341c86c0
34181ec0:	341c96f0 	.word	0x341c96f0
34181ec4:	341c86f0 	.word	0x341c86f0

34181ec8 <run_cmsis>:
34181ec8:	2301      	movs	r3, #1
34181eca:	b410      	push	{r4}
34181ecc:	4c04      	ldr	r4, [pc, #16]	@ (34181ee0 <run_cmsis+0x18>)
34181ece:	2200      	movs	r2, #0
34181ed0:	6023      	str	r3, [r4, #0]
34181ed2:	4904      	ldr	r1, [pc, #16]	@ (34181ee4 <run_cmsis+0x1c>)
34181ed4:	4804      	ldr	r0, [pc, #16]	@ (34181ee8 <run_cmsis+0x20>)
34181ed6:	f85d 4b04 	ldr.w	r4, [sp], #4
34181eda:	f007 bd3d 	b.w	34189958 <arm_cfft_f32>
34181ede:	bf00      	nop
34181ee0:	341c86c0 	.word	0x341c86c0
34181ee4:	341c96f0 	.word	0x341c96f0
34181ee8:	341c86c4 	.word	0x341c86c4

34181eec <prepare>:
34181eec:	b508      	push	{r3, lr}
34181eee:	f44f 5280 	mov.w	r2, #4096	@ 0x1000
34181ef2:	4904      	ldr	r1, [pc, #16]	@ (34181f04 <prepare+0x18>)
34181ef4:	4804      	ldr	r0, [pc, #16]	@ (34181f08 <prepare+0x1c>)
34181ef6:	f008 fda0 	bl	3418aa3a <memcpy>
34181efa:	e8bd 4008 	ldmia.w	sp!, {r3, lr}
34181efe:	4803      	ldr	r0, [pc, #12]	@ (34181f0c <prepare+0x20>)
34181f00:	f007 be90 	b.w	34189c24 <arm_cfft_init_512_f32>
34181f04:	341c1404 	.word	0x341c1404
34181f08:	341c96f0 	.word	0x341c96f0
34181f0c:	341c86c4 	.word	0x341c86c4

34181f10 <HAL_InitTick>:
34181f10:	b538      	push	{r3, r4, r5, lr}
34181f12:	4b0f      	ldr	r3, [pc, #60]	@ (34181f50 <HAL_InitTick+0x40>)
34181f14:	781b      	ldrb	r3, [r3, #0]
34181f16:	b90b      	cbnz	r3, 34181f1c <HAL_InitTick+0xc>
34181f18:	2001      	movs	r0, #1
34181f1a:	bd38      	pop	{r3, r4, r5, pc}
34181f1c:	f44f 727a 	mov.w	r2, #1000	@ 0x3e8
34181f20:	fbb2 f3f3 	udiv	r3, r2, r3
34181f24:	490b      	ldr	r1, [pc, #44]	@ (34181f54 <HAL_InitTick+0x44>)
34181f26:	4605      	mov	r5, r0
34181f28:	6808      	ldr	r0, [r1, #0]
34181f2a:	fbb0 f0f3 	udiv	r0, r0, r3
34181f2e:	f000 f885 	bl	3418203c <HAL_SYSTICK_Config>
34181f32:	4604      	mov	r4, r0
34181f34:	2800      	cmp	r0, #0
34181f36:	d1ef      	bne.n	34181f18 <HAL_InitTick+0x8>
34181f38:	2d0f      	cmp	r5, #15
34181f3a:	d8ed      	bhi.n	34181f18 <HAL_InitTick+0x8>
34181f3c:	4602      	mov	r2, r0
34181f3e:	4629      	mov	r1, r5
34181f40:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34181f44:	f000 f840 	bl	34181fc8 <HAL_NVIC_SetPriority>
34181f48:	4b03      	ldr	r3, [pc, #12]	@ (34181f58 <HAL_InitTick+0x48>)
34181f4a:	4620      	mov	r0, r4
34181f4c:	601d      	str	r5, [r3, #0]
34181f4e:	bd38      	pop	{r3, r4, r5, pc}
34181f50:	341c3808 	.word	0x341c3808
34181f54:	341c3810 	.word	0x341c3810
34181f58:	341c380c 	.word	0x341c380c

34181f5c <HAL_Init>:
34181f5c:	2003      	movs	r0, #3
34181f5e:	b510      	push	{r4, lr}
34181f60:	f000 f820 	bl	34181fa4 <HAL_NVIC_SetPriorityGrouping>
34181f64:	f006 fdd2 	bl	34188b0c <SystemCoreClockUpdate>
34181f68:	200f      	movs	r0, #15
34181f6a:	f7ff ffd1 	bl	34181f10 <HAL_InitTick>
34181f6e:	b110      	cbz	r0, 34181f76 <HAL_Init+0x1a>
34181f70:	2401      	movs	r4, #1
34181f72:	4620      	mov	r0, r4
34181f74:	bd10      	pop	{r4, pc}
34181f76:	4604      	mov	r4, r0
34181f78:	f006 fc4c 	bl	34188814 <HAL_MspInit>
34181f7c:	4620      	mov	r0, r4
34181f7e:	bd10      	pop	{r4, pc}

34181f80 <HAL_IncTick>:
34181f80:	4a03      	ldr	r2, [pc, #12]	@ (34181f90 <HAL_IncTick+0x10>)
34181f82:	4b04      	ldr	r3, [pc, #16]	@ (34181f94 <HAL_IncTick+0x14>)
34181f84:	6811      	ldr	r1, [r2, #0]
34181f86:	781b      	ldrb	r3, [r3, #0]
34181f88:	440b      	add	r3, r1
34181f8a:	6013      	str	r3, [r2, #0]
34181f8c:	4770      	bx	lr
34181f8e:	bf00      	nop
34181f90:	341ca6f0 	.word	0x341ca6f0
34181f94:	341c3808 	.word	0x341c3808

34181f98 <HAL_GetTick>:
34181f98:	4b01      	ldr	r3, [pc, #4]	@ (34181fa0 <HAL_GetTick+0x8>)
34181f9a:	6818      	ldr	r0, [r3, #0]
34181f9c:	4770      	bx	lr
34181f9e:	bf00      	nop
34181fa0:	341ca6f0 	.word	0x341ca6f0

34181fa4 <HAL_NVIC_SetPriorityGrouping>:
34181fa4:	f64f 0cff 	movw	ip, #63743	@ 0xf8ff
34181fa8:	4906      	ldr	r1, [pc, #24]	@ (34181fc4 <HAL_NVIC_SetPriorityGrouping+0x20>)
34181faa:	0203      	lsls	r3, r0, #8
34181fac:	68ca      	ldr	r2, [r1, #12]
34181fae:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34181fb2:	ea02 020c 	and.w	r2, r2, ip
34181fb6:	4313      	orrs	r3, r2
34181fb8:	f043 63bf 	orr.w	r3, r3, #100139008	@ 0x5f80000
34181fbc:	f443 3300 	orr.w	r3, r3, #131072	@ 0x20000
34181fc0:	60cb      	str	r3, [r1, #12]
34181fc2:	4770      	bx	lr
34181fc4:	e000ed00 	.word	0xe000ed00

34181fc8 <HAL_NVIC_SetPriority>:
34181fc8:	4b1a      	ldr	r3, [pc, #104]	@ (34182034 <HAL_NVIC_SetPriority+0x6c>)
34181fca:	b510      	push	{r4, lr}
34181fcc:	68db      	ldr	r3, [r3, #12]
34181fce:	f3c3 2302 	ubfx	r3, r3, #8, #3
34181fd2:	f1c3 0e07 	rsb	lr, r3, #7
34181fd6:	f1be 0f04 	cmp.w	lr, #4
34181fda:	f103 0404 	add.w	r4, r3, #4
34181fde:	bf28      	it	cs
34181fe0:	f04f 0e04 	movcs.w	lr, #4
34181fe4:	2c06      	cmp	r4, #6
34181fe6:	d91b      	bls.n	34182020 <HAL_NVIC_SetPriority+0x58>
34181fe8:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
34181fec:	f1a3 0c03 	sub.w	ip, r3, #3
34181ff0:	fa04 f30c 	lsl.w	r3, r4, ip
34181ff4:	ea22 0203 	bic.w	r2, r2, r3
34181ff8:	f04f 33ff 	mov.w	r3, #4294967295	@ 0xffffffff
34181ffc:	fa03 f30e 	lsl.w	r3, r3, lr
34182000:	ea21 0303 	bic.w	r3, r1, r3
34182004:	fa03 f30c 	lsl.w	r3, r3, ip
34182008:	4313      	orrs	r3, r2
3418200a:	011b      	lsls	r3, r3, #4
3418200c:	2800      	cmp	r0, #0
3418200e:	b2db      	uxtb	r3, r3
34182010:	db09      	blt.n	34182026 <HAL_NVIC_SetPriority+0x5e>
34182012:	f100 4060 	add.w	r0, r0, #3758096384	@ 0xe0000000
34182016:	f500 4061 	add.w	r0, r0, #57600	@ 0xe100
3418201a:	f880 3300 	strb.w	r3, [r0, #768]	@ 0x300
3418201e:	bd10      	pop	{r4, pc}
34182020:	2200      	movs	r2, #0
34182022:	4694      	mov	ip, r2
34182024:	e7e8      	b.n	34181ff8 <HAL_NVIC_SetPriority+0x30>
34182026:	4a04      	ldr	r2, [pc, #16]	@ (34182038 <HAL_NVIC_SetPriority+0x70>)
34182028:	f000 000f 	and.w	r0, r0, #15
3418202c:	4402      	add	r2, r0
3418202e:	7613      	strb	r3, [r2, #24]
34182030:	bd10      	pop	{r4, pc}
34182032:	bf00      	nop
34182034:	e000ed00 	.word	0xe000ed00
34182038:	e000ecfc 	.word	0xe000ecfc

3418203c <HAL_SYSTICK_Config>:
3418203c:	3801      	subs	r0, #1
3418203e:	f1b0 7f80 	cmp.w	r0, #16777216	@ 0x1000000
34182042:	d301      	bcc.n	34182048 <HAL_SYSTICK_Config+0xc>
34182044:	2001      	movs	r0, #1
34182046:	4770      	bx	lr
34182048:	f04f 23e0 	mov.w	r3, #3758153728	@ 0xe000e000
3418204c:	f04f 0cf0 	mov.w	ip, #240	@ 0xf0
34182050:	2200      	movs	r2, #0
34182052:	2107      	movs	r1, #7
34182054:	b410      	push	{r4}
34182056:	4c05      	ldr	r4, [pc, #20]	@ (3418206c <HAL_SYSTICK_Config+0x30>)
34182058:	6158      	str	r0, [r3, #20]
3418205a:	f884 c023 	strb.w	ip, [r4, #35]	@ 0x23
3418205e:	4610      	mov	r0, r2
34182060:	619a      	str	r2, [r3, #24]
34182062:	f85d 4b04 	ldr.w	r4, [sp], #4
34182066:	6119      	str	r1, [r3, #16]
34182068:	4770      	bx	lr
3418206a:	bf00      	nop
3418206c:	e000ed00 	.word	0xe000ed00

34182070 <HAL_GPIO_Init>:
34182070:	680b      	ldr	r3, [r1, #0]
34182072:	2b00      	cmp	r3, #0
34182074:	f000 81d1 	beq.w	3418241a <HAL_GPIO_Init+0x3aa>
34182078:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418207c:	4a81      	ldr	r2, [pc, #516]	@ (34182284 <HAL_GPIO_Init+0x214>)
3418207e:	b083      	sub	sp, #12
34182080:	4290      	cmp	r0, r2
34182082:	f04f 0200 	mov.w	r2, #0
34182086:	f000 80f9 	beq.w	3418227c <HAL_GPIO_Init+0x20c>
3418208a:	f04f 0b01 	mov.w	fp, #1
3418208e:	f8df 8200 	ldr.w	r8, [pc, #512]	@ 34182290 <HAL_GPIO_Init+0x220>
34182092:	9100      	str	r1, [sp, #0]
34182094:	fa0b fc02 	lsl.w	ip, fp, r2
34182098:	ea1c 0903 	ands.w	r9, ip, r3
3418209c:	f000 80a3 	beq.w	341821e6 <HAL_GPIO_Init+0x176>
341820a0:	9900      	ldr	r1, [sp, #0]
341820a2:	0054      	lsls	r4, r2, #1
341820a4:	684d      	ldr	r5, [r1, #4]
341820a6:	2103      	movs	r1, #3
341820a8:	f005 0703 	and.w	r7, r5, #3
341820ac:	fa01 f604 	lsl.w	r6, r1, r4
341820b0:	f107 3eff 	add.w	lr, r7, #4294967295	@ 0xffffffff
341820b4:	9900      	ldr	r1, [sp, #0]
341820b6:	f1be 0f01 	cmp.w	lr, #1
341820ba:	ea6f 0606 	mvn.w	r6, r6
341820be:	f8d1 a008 	ldr.w	sl, [r1, #8]
341820c2:	f240 8098 	bls.w	341821f6 <HAL_GPIO_Init+0x186>
341820c6:	2f03      	cmp	r7, #3
341820c8:	d102      	bne.n	341820d0 <HAL_GPIO_Init+0x60>
341820ca:	f1ba 0f01 	cmp.w	sl, #1
341820ce:	d009      	beq.n	341820e4 <HAL_GPIO_Init+0x74>
341820d0:	f8d0 c00c 	ldr.w	ip, [r0, #12]
341820d4:	fa0a fa04 	lsl.w	sl, sl, r4
341820d8:	ea0c 0c06 	and.w	ip, ip, r6
341820dc:	ea4a 0a0c 	orr.w	sl, sl, ip
341820e0:	f8c0 a00c 	str.w	sl, [r0, #12]
341820e4:	fa07 f404 	lsl.w	r4, r7, r4
341820e8:	6807      	ldr	r7, [r0, #0]
341820ea:	f415 3f40 	tst.w	r5, #196608	@ 0x30000
341820ee:	ea06 0607 	and.w	r6, r6, r7
341820f2:	ea44 0406 	orr.w	r4, r4, r6
341820f6:	6004      	str	r4, [r0, #0]
341820f8:	d075      	beq.n	341821e6 <HAL_GPIO_Init+0x176>
341820fa:	210f      	movs	r1, #15
341820fc:	f022 0403 	bic.w	r4, r2, #3
34182100:	f002 0703 	and.w	r7, r2, #3
34182104:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
34182108:	00ff      	lsls	r7, r7, #3
3418210a:	fa01 fc07 	lsl.w	ip, r1, r7
3418210e:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
34182112:	495d      	ldr	r1, [pc, #372]	@ (34182288 <HAL_GPIO_Init+0x218>)
34182114:	6e26      	ldr	r6, [r4, #96]	@ 0x60
34182116:	4288      	cmp	r0, r1
34182118:	ea26 060c 	bic.w	r6, r6, ip
3418211c:	f000 80a8 	beq.w	34182270 <HAL_GPIO_Init+0x200>
34182120:	495a      	ldr	r1, [pc, #360]	@ (3418228c <HAL_GPIO_Init+0x21c>)
34182122:	4288      	cmp	r0, r1
34182124:	d033      	beq.n	3418218e <HAL_GPIO_Init+0x11e>
34182126:	f8df c16c 	ldr.w	ip, [pc, #364]	@ 34182294 <HAL_GPIO_Init+0x224>
3418212a:	4560      	cmp	r0, ip
3418212c:	f000 816f 	beq.w	3418240e <HAL_GPIO_Init+0x39e>
34182130:	f8df c164 	ldr.w	ip, [pc, #356]	@ 34182298 <HAL_GPIO_Init+0x228>
34182134:	4560      	cmp	r0, ip
34182136:	f000 8171 	beq.w	3418241c <HAL_GPIO_Init+0x3ac>
3418213a:	f8df c160 	ldr.w	ip, [pc, #352]	@ 3418229c <HAL_GPIO_Init+0x22c>
3418213e:	4560      	cmp	r0, ip
34182140:	f000 815f 	beq.w	34182402 <HAL_GPIO_Init+0x392>
34182144:	f8df c158 	ldr.w	ip, [pc, #344]	@ 341822a0 <HAL_GPIO_Init+0x230>
34182148:	4560      	cmp	r0, ip
3418214a:	f000 8173 	beq.w	34182434 <HAL_GPIO_Init+0x3c4>
3418214e:	f8df c154 	ldr.w	ip, [pc, #340]	@ 341822a4 <HAL_GPIO_Init+0x234>
34182152:	4560      	cmp	r0, ip
34182154:	f000 8174 	beq.w	34182440 <HAL_GPIO_Init+0x3d0>
34182158:	f8df c14c 	ldr.w	ip, [pc, #332]	@ 341822a8 <HAL_GPIO_Init+0x238>
3418215c:	4560      	cmp	r0, ip
3418215e:	f000 8175 	beq.w	3418244c <HAL_GPIO_Init+0x3dc>
34182162:	f8df c148 	ldr.w	ip, [pc, #328]	@ 341822ac <HAL_GPIO_Init+0x23c>
34182166:	4560      	cmp	r0, ip
34182168:	f000 815e 	beq.w	34182428 <HAL_GPIO_Init+0x3b8>
3418216c:	f8df c140 	ldr.w	ip, [pc, #320]	@ 341822b0 <HAL_GPIO_Init+0x240>
34182170:	4560      	cmp	r0, ip
34182172:	f000 8171 	beq.w	34182458 <HAL_GPIO_Init+0x3e8>
34182176:	f8df c13c 	ldr.w	ip, [pc, #316]	@ 341822b4 <HAL_GPIO_Init+0x244>
3418217a:	4560      	cmp	r0, ip
3418217c:	bf0c      	ite	eq
3418217e:	f04f 0c0b 	moveq.w	ip, #11
34182182:	f04f 0c10 	movne.w	ip, #16
34182186:	fa0c f707 	lsl.w	r7, ip, r7
3418218a:	433e      	orrs	r6, r7
3418218c:	e004      	b.n	34182198 <HAL_GPIO_Init+0x128>
3418218e:	f04f 0c02 	mov.w	ip, #2
34182192:	fa0c f707 	lsl.w	r7, ip, r7
34182196:	433e      	orrs	r6, r7
34182198:	6626      	str	r6, [r4, #96]	@ 0x60
3418219a:	ea6f 0609 	mvn.w	r6, r9
3418219e:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
341821a2:	03ef      	lsls	r7, r5, #15
341821a4:	bf54      	ite	pl
341821a6:	4034      	andpl	r4, r6
341821a8:	ea49 0404 	orrmi.w	r4, r9, r4
341821ac:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
341821b0:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
341821b4:	03a9      	lsls	r1, r5, #14
341821b6:	bf54      	ite	pl
341821b8:	4034      	andpl	r4, r6
341821ba:	ea49 0404 	orrmi.w	r4, r9, r4
341821be:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
341821c2:	f8d8 4000 	ldr.w	r4, [r8]
341821c6:	02ef      	lsls	r7, r5, #11
341821c8:	bf54      	ite	pl
341821ca:	4034      	andpl	r4, r6
341821cc:	ea49 0404 	orrmi.w	r4, r9, r4
341821d0:	f8c8 4000 	str.w	r4, [r8]
341821d4:	f8d8 4004 	ldr.w	r4, [r8, #4]
341821d8:	02a9      	lsls	r1, r5, #10
341821da:	bf54      	ite	pl
341821dc:	4034      	andpl	r4, r6
341821de:	ea49 0404 	orrmi.w	r4, r9, r4
341821e2:	f8c8 4004 	str.w	r4, [r8, #4]
341821e6:	3201      	adds	r2, #1
341821e8:	fa33 f402 	lsrs.w	r4, r3, r2
341821ec:	f47f af52 	bne.w	34182094 <HAL_GPIO_Init+0x24>
341821f0:	b003      	add	sp, #12
341821f2:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341821f6:	f8d0 e008 	ldr.w	lr, [r0, #8]
341821fa:	68c9      	ldr	r1, [r1, #12]
341821fc:	ea0e 0e06 	and.w	lr, lr, r6
34182200:	40a1      	lsls	r1, r4
34182202:	ea41 0e0e 	orr.w	lr, r1, lr
34182206:	f8c0 e008 	str.w	lr, [r0, #8]
3418220a:	f8d0 e004 	ldr.w	lr, [r0, #4]
3418220e:	fa0a fa04 	lsl.w	sl, sl, r4
34182212:	ea2e 0e0c 	bic.w	lr, lr, ip
34182216:	f3c5 1c00 	ubfx	ip, r5, #4, #1
3418221a:	fa0c fc02 	lsl.w	ip, ip, r2
3418221e:	ea4c 0c0e 	orr.w	ip, ip, lr
34182222:	f8c0 c004 	str.w	ip, [r0, #4]
34182226:	f8d0 c00c 	ldr.w	ip, [r0, #12]
3418222a:	2f02      	cmp	r7, #2
3418222c:	ea0c 0c06 	and.w	ip, ip, r6
34182230:	ea4a 0a0c 	orr.w	sl, sl, ip
34182234:	f8c0 a00c 	str.w	sl, [r0, #12]
34182238:	f47f af54 	bne.w	341820e4 <HAL_GPIO_Init+0x74>
3418223c:	ea4f 0ed2 	mov.w	lr, r2, lsr #3
34182240:	eb00 0e8e 	add.w	lr, r0, lr, lsl #2
34182244:	f8de 1020 	ldr.w	r1, [lr, #32]
34182248:	f002 0c07 	and.w	ip, r2, #7
3418224c:	9101      	str	r1, [sp, #4]
3418224e:	9900      	ldr	r1, [sp, #0]
34182250:	ea4f 0c8c 	mov.w	ip, ip, lsl #2
34182254:	6909      	ldr	r1, [r1, #16]
34182256:	fa01 fa0c 	lsl.w	sl, r1, ip
3418225a:	210f      	movs	r1, #15
3418225c:	fa01 fc0c 	lsl.w	ip, r1, ip
34182260:	9901      	ldr	r1, [sp, #4]
34182262:	ea21 0c0c 	bic.w	ip, r1, ip
34182266:	ea4a 0a0c 	orr.w	sl, sl, ip
3418226a:	f8ce a020 	str.w	sl, [lr, #32]
3418226e:	e739      	b.n	341820e4 <HAL_GPIO_Init+0x74>
34182270:	f04f 0c01 	mov.w	ip, #1
34182274:	fa0c f707 	lsl.w	r7, ip, r7
34182278:	433e      	orrs	r6, r7
3418227a:	e78d      	b.n	34182198 <HAL_GPIO_Init+0x128>
3418227c:	f8df 8010 	ldr.w	r8, [pc, #16]	@ 34182290 <HAL_GPIO_Init+0x220>
34182280:	e062      	b.n	34182348 <HAL_GPIO_Init+0x2d8>
34182282:	bf00      	nop
34182284:	56020000 	.word	0x56020000
34182288:	56020400 	.word	0x56020400
3418228c:	56020800 	.word	0x56020800
34182290:	56025000 	.word	0x56025000
34182294:	56020c00 	.word	0x56020c00
34182298:	56021000 	.word	0x56021000
3418229c:	56021400 	.word	0x56021400
341822a0:	56021800 	.word	0x56021800
341822a4:	56021c00 	.word	0x56021c00
341822a8:	56023400 	.word	0x56023400
341822ac:	56023800 	.word	0x56023800
341822b0:	56023c00 	.word	0x56023c00
341822b4:	56024000 	.word	0x56024000
341822b8:	2c03      	cmp	r4, #3
341822ba:	d101      	bne.n	341822c0 <HAL_GPIO_Init+0x250>
341822bc:	2e01      	cmp	r6, #1
341822be:	d006      	beq.n	341822ce <HAL_GPIO_Init+0x25e>
341822c0:	68c5      	ldr	r5, [r0, #12]
341822c2:	fa06 f60e 	lsl.w	r6, r6, lr
341822c6:	ea0c 0505 	and.w	r5, ip, r5
341822ca:	432e      	orrs	r6, r5
341822cc:	60c6      	str	r6, [r0, #12]
341822ce:	6805      	ldr	r5, [r0, #0]
341822d0:	fa04 f40e 	lsl.w	r4, r4, lr
341822d4:	ea05 050c 	and.w	r5, r5, ip
341822d8:	432c      	orrs	r4, r5
341822da:	f417 3f40 	tst.w	r7, #196608	@ 0x30000
341822de:	6004      	str	r4, [r0, #0]
341822e0:	d02d      	beq.n	3418233e <HAL_GPIO_Init+0x2ce>
341822e2:	260f      	movs	r6, #15
341822e4:	f022 0403 	bic.w	r4, r2, #3
341822e8:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
341822ec:	f002 0503 	and.w	r5, r2, #3
341822f0:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
341822f4:	00ed      	lsls	r5, r5, #3
341822f6:	fa06 f505 	lsl.w	r5, r6, r5
341822fa:	6e26      	ldr	r6, [r4, #96]	@ 0x60
341822fc:	ea26 0505 	bic.w	r5, r6, r5
34182300:	6625      	str	r5, [r4, #96]	@ 0x60
34182302:	03fe      	lsls	r6, r7, #15
34182304:	ea6f 0509 	mvn.w	r5, r9
34182308:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
3418230c:	d476      	bmi.n	341823fc <HAL_GPIO_Init+0x38c>
3418230e:	402c      	ands	r4, r5
34182310:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
34182314:	03be      	lsls	r6, r7, #14
34182316:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
3418231a:	d46c      	bmi.n	341823f6 <HAL_GPIO_Init+0x386>
3418231c:	402c      	ands	r4, r5
3418231e:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
34182322:	02fe      	lsls	r6, r7, #11
34182324:	f8d8 4000 	ldr.w	r4, [r8]
34182328:	d462      	bmi.n	341823f0 <HAL_GPIO_Init+0x380>
3418232a:	402c      	ands	r4, r5
3418232c:	f8c8 4000 	str.w	r4, [r8]
34182330:	02be      	lsls	r6, r7, #10
34182332:	f8d8 4004 	ldr.w	r4, [r8, #4]
34182336:	d458      	bmi.n	341823ea <HAL_GPIO_Init+0x37a>
34182338:	402c      	ands	r4, r5
3418233a:	f8c8 4004 	str.w	r4, [r8, #4]
3418233e:	3201      	adds	r2, #1
34182340:	fa33 f402 	lsrs.w	r4, r3, r2
34182344:	f43f af54 	beq.w	341821f0 <HAL_GPIO_Init+0x180>
34182348:	2401      	movs	r4, #1
3418234a:	fa04 f502 	lsl.w	r5, r4, r2
3418234e:	ea13 0905 	ands.w	r9, r3, r5
34182352:	d0f4      	beq.n	3418233e <HAL_GPIO_Init+0x2ce>
34182354:	2603      	movs	r6, #3
34182356:	684f      	ldr	r7, [r1, #4]
34182358:	fa02 fe04 	lsl.w	lr, r2, r4
3418235c:	f007 0403 	and.w	r4, r7, #3
34182360:	f104 3aff 	add.w	sl, r4, #4294967295	@ 0xffffffff
34182364:	fa06 fc0e 	lsl.w	ip, r6, lr
34182368:	f1ba 0f01 	cmp.w	sl, #1
3418236c:	ea6f 0c0c 	mvn.w	ip, ip
34182370:	688e      	ldr	r6, [r1, #8]
34182372:	d8a1      	bhi.n	341822b8 <HAL_GPIO_Init+0x248>
34182374:	fa06 f60e 	lsl.w	r6, r6, lr
34182378:	f8d0 b008 	ldr.w	fp, [r0, #8]
3418237c:	9600      	str	r6, [sp, #0]
3418237e:	68ce      	ldr	r6, [r1, #12]
34182380:	ea0c 0b0b 	and.w	fp, ip, fp
34182384:	fa06 fa0e 	lsl.w	sl, r6, lr
34182388:	ea4a 0a0b 	orr.w	sl, sl, fp
3418238c:	f8c0 a008 	str.w	sl, [r0, #8]
34182390:	f8d0 a004 	ldr.w	sl, [r0, #4]
34182394:	9e00      	ldr	r6, [sp, #0]
34182396:	ea2a 0a05 	bic.w	sl, sl, r5
3418239a:	f3c7 1500 	ubfx	r5, r7, #4, #1
3418239e:	4095      	lsls	r5, r2
341823a0:	ea45 050a 	orr.w	r5, r5, sl
341823a4:	6045      	str	r5, [r0, #4]
341823a6:	68c5      	ldr	r5, [r0, #12]
341823a8:	2c02      	cmp	r4, #2
341823aa:	ea0c 0505 	and.w	r5, ip, r5
341823ae:	ea46 0605 	orr.w	r6, r6, r5
341823b2:	60c6      	str	r6, [r0, #12]
341823b4:	d18b      	bne.n	341822ce <HAL_GPIO_Init+0x25e>
341823b6:	690d      	ldr	r5, [r1, #16]
341823b8:	f002 0a07 	and.w	sl, r2, #7
341823bc:	ea4f 0a8a 	mov.w	sl, sl, lsl #2
341823c0:	fa05 f50a 	lsl.w	r5, r5, sl
341823c4:	9500      	str	r5, [sp, #0]
341823c6:	250f      	movs	r5, #15
341823c8:	08d6      	lsrs	r6, r2, #3
341823ca:	00b6      	lsls	r6, r6, #2
341823cc:	f106 46ac 	add.w	r6, r6, #1442840576	@ 0x56000000
341823d0:	f506 3600 	add.w	r6, r6, #131072	@ 0x20000
341823d4:	f8d6 b020 	ldr.w	fp, [r6, #32]
341823d8:	fa05 fa0a 	lsl.w	sl, r5, sl
341823dc:	9d00      	ldr	r5, [sp, #0]
341823de:	ea2b 0b0a 	bic.w	fp, fp, sl
341823e2:	ea45 050b 	orr.w	r5, r5, fp
341823e6:	6235      	str	r5, [r6, #32]
341823e8:	e771      	b.n	341822ce <HAL_GPIO_Init+0x25e>
341823ea:	ea49 0404 	orr.w	r4, r9, r4
341823ee:	e7a4      	b.n	3418233a <HAL_GPIO_Init+0x2ca>
341823f0:	ea44 0409 	orr.w	r4, r4, r9
341823f4:	e79a      	b.n	3418232c <HAL_GPIO_Init+0x2bc>
341823f6:	ea44 0409 	orr.w	r4, r4, r9
341823fa:	e790      	b.n	3418231e <HAL_GPIO_Init+0x2ae>
341823fc:	ea44 0409 	orr.w	r4, r4, r9
34182400:	e786      	b.n	34182310 <HAL_GPIO_Init+0x2a0>
34182402:	f04f 0c05 	mov.w	ip, #5
34182406:	fa0c f707 	lsl.w	r7, ip, r7
3418240a:	433e      	orrs	r6, r7
3418240c:	e6c4      	b.n	34182198 <HAL_GPIO_Init+0x128>
3418240e:	f04f 0c03 	mov.w	ip, #3
34182412:	fa0c f707 	lsl.w	r7, ip, r7
34182416:	433e      	orrs	r6, r7
34182418:	e6be      	b.n	34182198 <HAL_GPIO_Init+0x128>
3418241a:	4770      	bx	lr
3418241c:	f04f 0c04 	mov.w	ip, #4
34182420:	fa0c f707 	lsl.w	r7, ip, r7
34182424:	433e      	orrs	r6, r7
34182426:	e6b7      	b.n	34182198 <HAL_GPIO_Init+0x128>
34182428:	f04f 0c09 	mov.w	ip, #9
3418242c:	fa0c f707 	lsl.w	r7, ip, r7
34182430:	433e      	orrs	r6, r7
34182432:	e6b1      	b.n	34182198 <HAL_GPIO_Init+0x128>
34182434:	f04f 0c06 	mov.w	ip, #6
34182438:	fa0c f707 	lsl.w	r7, ip, r7
3418243c:	433e      	orrs	r6, r7
3418243e:	e6ab      	b.n	34182198 <HAL_GPIO_Init+0x128>
34182440:	f04f 0c07 	mov.w	ip, #7
34182444:	fa0c f707 	lsl.w	r7, ip, r7
34182448:	433e      	orrs	r6, r7
3418244a:	e6a5      	b.n	34182198 <HAL_GPIO_Init+0x128>
3418244c:	f04f 0c08 	mov.w	ip, #8
34182450:	fa0c f707 	lsl.w	r7, ip, r7
34182454:	433e      	orrs	r6, r7
34182456:	e69f      	b.n	34182198 <HAL_GPIO_Init+0x128>
34182458:	f04f 0c0a 	mov.w	ip, #10
3418245c:	fa0c f707 	lsl.w	r7, ip, r7
34182460:	433e      	orrs	r6, r7
34182462:	e699      	b.n	34182198 <HAL_GPIO_Init+0x128>

34182464 <HAL_GPIO_WritePin>:
34182464:	b10a      	cbz	r2, 3418246a <HAL_GPIO_WritePin+0x6>
34182466:	6181      	str	r1, [r0, #24]
34182468:	4770      	bx	lr
3418246a:	6281      	str	r1, [r0, #40]	@ 0x28
3418246c:	4770      	bx	lr
3418246e:	bf00      	nop

34182470 <HAL_PWREx_ConfigSupply>:
34182470:	b538      	push	{r3, r4, r5, lr}
34182472:	4c0b      	ldr	r4, [pc, #44]	@ (341824a0 <HAL_PWREx_ConfigSupply+0x30>)
34182474:	6823      	ldr	r3, [r4, #0]
34182476:	f023 0304 	bic.w	r3, r3, #4
3418247a:	4303      	orrs	r3, r0
3418247c:	6023      	str	r3, [r4, #0]
3418247e:	f7ff fd8b 	bl	34181f98 <HAL_GetTick>
34182482:	4605      	mov	r5, r0
34182484:	e005      	b.n	34182492 <HAL_PWREx_ConfigSupply+0x22>
34182486:	f7ff fd87 	bl	34181f98 <HAL_GetTick>
3418248a:	1b40      	subs	r0, r0, r5
3418248c:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
34182490:	d804      	bhi.n	3418249c <HAL_PWREx_ConfigSupply+0x2c>
34182492:	6a23      	ldr	r3, [r4, #32]
34182494:	039b      	lsls	r3, r3, #14
34182496:	d5f6      	bpl.n	34182486 <HAL_PWREx_ConfigSupply+0x16>
34182498:	2000      	movs	r0, #0
3418249a:	bd38      	pop	{r3, r4, r5, pc}
3418249c:	2001      	movs	r0, #1
3418249e:	bd38      	pop	{r3, r4, r5, pc}
341824a0:	56024800 	.word	0x56024800

341824a4 <HAL_PWREx_ControlVoltageScaling>:
341824a4:	b538      	push	{r3, r4, r5, lr}
341824a6:	4c0b      	ldr	r4, [pc, #44]	@ (341824d4 <HAL_PWREx_ControlVoltageScaling+0x30>)
341824a8:	6a23      	ldr	r3, [r4, #32]
341824aa:	f023 0301 	bic.w	r3, r3, #1
341824ae:	4303      	orrs	r3, r0
341824b0:	6223      	str	r3, [r4, #32]
341824b2:	f7ff fd71 	bl	34181f98 <HAL_GetTick>
341824b6:	4605      	mov	r5, r0
341824b8:	e005      	b.n	341824c6 <HAL_PWREx_ControlVoltageScaling+0x22>
341824ba:	f7ff fd6d 	bl	34181f98 <HAL_GetTick>
341824be:	1b40      	subs	r0, r0, r5
341824c0:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
341824c4:	d804      	bhi.n	341824d0 <HAL_PWREx_ControlVoltageScaling+0x2c>
341824c6:	6a23      	ldr	r3, [r4, #32]
341824c8:	079b      	lsls	r3, r3, #30
341824ca:	d5f6      	bpl.n	341824ba <HAL_PWREx_ControlVoltageScaling+0x16>
341824cc:	2000      	movs	r0, #0
341824ce:	bd38      	pop	{r3, r4, r5, pc}
341824d0:	2001      	movs	r0, #1
341824d2:	bd38      	pop	{r3, r4, r5, pc}
341824d4:	56024800 	.word	0x56024800

341824d8 <RCC_IC_CheckPLLSources>:
341824d8:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
341824dc:	d042      	beq.n	34182564 <RCC_IC_CheckPLLSources+0x8c>
341824de:	d813      	bhi.n	34182508 <RCC_IC_CheckPLLSources+0x30>
341824e0:	2800      	cmp	r0, #0
341824e2:	d048      	beq.n	34182576 <RCC_IC_CheckPLLSources+0x9e>
341824e4:	4b2e      	ldr	r3, [pc, #184]	@ (341825a0 <RCC_IC_CheckPLLSources+0xc8>)
341824e6:	685a      	ldr	r2, [r3, #4]
341824e8:	0590      	lsls	r0, r2, #22
341824ea:	d554      	bpl.n	34182596 <RCC_IC_CheckPLLSources+0xbe>
341824ec:	2001      	movs	r0, #1
341824ee:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341824f2:	d017      	beq.n	34182524 <RCC_IC_CheckPLLSources+0x4c>
341824f4:	d81f      	bhi.n	34182536 <RCC_IC_CheckPLLSources+0x5e>
341824f6:	b361      	cbz	r1, 34182552 <RCC_IC_CheckPLLSources+0x7a>
341824f8:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
341824fc:	d127      	bne.n	3418254e <RCC_IC_CheckPLLSources+0x76>
341824fe:	4b28      	ldr	r3, [pc, #160]	@ (341825a0 <RCC_IC_CheckPLLSources+0xc8>)
34182500:	685a      	ldr	r2, [r3, #4]
34182502:	0592      	lsls	r2, r2, #22
34182504:	d540      	bpl.n	34182588 <RCC_IC_CheckPLLSources+0xb0>
34182506:	4770      	bx	lr
34182508:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
3418250c:	d141      	bne.n	34182592 <RCC_IC_CheckPLLSources+0xba>
3418250e:	4b24      	ldr	r3, [pc, #144]	@ (341825a0 <RCC_IC_CheckPLLSources+0xc8>)
34182510:	685a      	ldr	r2, [r3, #4]
34182512:	0510      	lsls	r0, r2, #20
34182514:	d4ea      	bmi.n	341824ec <RCC_IC_CheckPLLSources+0x14>
34182516:	f8d3 00b0 	ldr.w	r0, [r3, #176]	@ 0xb0
3418251a:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
3418251e:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34182522:	d1e7      	bne.n	341824f4 <RCC_IC_CheckPLLSources+0x1c>
34182524:	4b1e      	ldr	r3, [pc, #120]	@ (341825a0 <RCC_IC_CheckPLLSources+0xc8>)
34182526:	685a      	ldr	r2, [r3, #4]
34182528:	0551      	lsls	r1, r2, #21
3418252a:	d4ec      	bmi.n	34182506 <RCC_IC_CheckPLLSources+0x2e>
3418252c:	f8d3 30a0 	ldr.w	r3, [r3, #160]	@ 0xa0
34182530:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34182534:	4770      	bx	lr
34182536:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
3418253a:	d108      	bne.n	3418254e <RCC_IC_CheckPLLSources+0x76>
3418253c:	4b18      	ldr	r3, [pc, #96]	@ (341825a0 <RCC_IC_CheckPLLSources+0xc8>)
3418253e:	685a      	ldr	r2, [r3, #4]
34182540:	0512      	lsls	r2, r2, #20
34182542:	bf5c      	itt	pl
34182544:	f8d3 30b0 	ldrpl.w	r3, [r3, #176]	@ 0xb0
34182548:	ea00 60d3 	andpl.w	r0, r0, r3, lsr #27
3418254c:	4770      	bx	lr
3418254e:	2000      	movs	r0, #0
34182550:	4770      	bx	lr
34182552:	4b13      	ldr	r3, [pc, #76]	@ (341825a0 <RCC_IC_CheckPLLSources+0xc8>)
34182554:	685a      	ldr	r2, [r3, #4]
34182556:	05d1      	lsls	r1, r2, #23
34182558:	d4d5      	bmi.n	34182506 <RCC_IC_CheckPLLSources+0x2e>
3418255a:	f8d3 3080 	ldr.w	r3, [r3, #128]	@ 0x80
3418255e:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34182562:	4770      	bx	lr
34182564:	4b0e      	ldr	r3, [pc, #56]	@ (341825a0 <RCC_IC_CheckPLLSources+0xc8>)
34182566:	685a      	ldr	r2, [r3, #4]
34182568:	0552      	lsls	r2, r2, #21
3418256a:	d4bf      	bmi.n	341824ec <RCC_IC_CheckPLLSources+0x14>
3418256c:	f8d3 00a0 	ldr.w	r0, [r3, #160]	@ 0xa0
34182570:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34182574:	e7bb      	b.n	341824ee <RCC_IC_CheckPLLSources+0x16>
34182576:	4b0a      	ldr	r3, [pc, #40]	@ (341825a0 <RCC_IC_CheckPLLSources+0xc8>)
34182578:	685a      	ldr	r2, [r3, #4]
3418257a:	05d2      	lsls	r2, r2, #23
3418257c:	d4b6      	bmi.n	341824ec <RCC_IC_CheckPLLSources+0x14>
3418257e:	f8d3 0080 	ldr.w	r0, [r3, #128]	@ 0x80
34182582:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34182586:	e7b2      	b.n	341824ee <RCC_IC_CheckPLLSources+0x16>
34182588:	f8d3 3090 	ldr.w	r3, [r3, #144]	@ 0x90
3418258c:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34182590:	4770      	bx	lr
34182592:	2000      	movs	r0, #0
34182594:	e7ab      	b.n	341824ee <RCC_IC_CheckPLLSources+0x16>
34182596:	f8d3 0090 	ldr.w	r0, [r3, #144]	@ 0x90
3418259a:	f3c0 60c0 	ubfx	r0, r0, #27, #1
3418259e:	e7a6      	b.n	341824ee <RCC_IC_CheckPLLSources+0x16>
341825a0:	56028000 	.word	0x56028000

341825a4 <RCC_PLL_Config>:
341825a4:	680b      	ldr	r3, [r1, #0]
341825a6:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
341825aa:	2b02      	cmp	r3, #2
341825ac:	460c      	mov	r4, r1
341825ae:	4e66      	ldr	r6, [pc, #408]	@ (34182748 <RCC_PLL_Config+0x1a4>)
341825b0:	f8df 91a8 	ldr.w	r9, [pc, #424]	@ 3418275c <RCC_PLL_Config+0x1b8>
341825b4:	ea4f 1700 	mov.w	r7, r0, lsl #4
341825b8:	d007      	beq.n	341825ca <RCC_PLL_Config+0x26>
341825ba:	2b03      	cmp	r3, #3
341825bc:	d06b      	beq.n	34182696 <RCC_PLL_Config+0xf2>
341825be:	2b01      	cmp	r3, #1
341825c0:	f000 8091 	beq.w	341826e6 <RCC_PLL_Config+0x142>
341825c4:	2000      	movs	r0, #0
341825c6:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
341825ca:	f44f 7580 	mov.w	r5, #256	@ 0x100
341825ce:	4b5f      	ldr	r3, [pc, #380]	@ (3418274c <RCC_PLL_Config+0x1a8>)
341825d0:	4085      	lsls	r5, r0
341825d2:	601d      	str	r5, [r3, #0]
341825d4:	f7ff fce0 	bl	34181f98 <HAL_GetTick>
341825d8:	f8df a17c 	ldr.w	sl, [pc, #380]	@ 34182758 <RCC_PLL_Config+0x1b4>
341825dc:	4680      	mov	r8, r0
341825de:	e005      	b.n	341825ec <RCC_PLL_Config+0x48>
341825e0:	f7ff fcda 	bl	34181f98 <HAL_GetTick>
341825e4:	eba0 0308 	sub.w	r3, r0, r8
341825e8:	2b01      	cmp	r3, #1
341825ea:	d851      	bhi.n	34182690 <RCC_PLL_Config+0xec>
341825ec:	f8da 3004 	ldr.w	r3, [sl, #4]
341825f0:	ea35 0303 	bics.w	r3, r5, r3
341825f4:	d0f4      	beq.n	341825e0 <RCC_PLL_Config+0x3c>
341825f6:	f857 3009 	ldr.w	r3, [r7, r9]
341825fa:	4a55      	ldr	r2, [pc, #340]	@ (34182750 <RCC_PLL_Config+0x1ac>)
341825fc:	f043 0304 	orr.w	r3, r3, #4
34182600:	f847 3009 	str.w	r3, [r7, r9]
34182604:	59bb      	ldr	r3, [r7, r6]
34182606:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
3418260a:	51bb      	str	r3, [r7, r6]
3418260c:	6923      	ldr	r3, [r4, #16]
3418260e:	68a1      	ldr	r1, [r4, #8]
34182610:	021b      	lsls	r3, r3, #8
34182612:	ea43 5301 	orr.w	r3, r3, r1, lsl #20
34182616:	6861      	ldr	r1, [r4, #4]
34182618:	59b8      	ldr	r0, [r7, r6]
3418261a:	430b      	orrs	r3, r1
3418261c:	494d      	ldr	r1, [pc, #308]	@ (34182754 <RCC_PLL_Config+0x1b0>)
3418261e:	4001      	ands	r1, r0
34182620:	430b      	orrs	r3, r1
34182622:	51bb      	str	r3, [r7, r6]
34182624:	69a3      	ldr	r3, [r4, #24]
34182626:	f857 1009 	ldr.w	r1, [r7, r9]
3418262a:	6960      	ldr	r0, [r4, #20]
3418262c:	061b      	lsls	r3, r3, #24
3418262e:	f021 517c 	bic.w	r1, r1, #1056964608	@ 0x3f000000
34182632:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182636:	430b      	orrs	r3, r1
34182638:	f847 3009 	str.w	r3, [r7, r9]
3418263c:	58bb      	ldr	r3, [r7, r2]
3418263e:	68e1      	ldr	r1, [r4, #12]
34182640:	f003 437f 	and.w	r3, r3, #4278190080	@ 0xff000000
34182644:	430b      	orrs	r3, r1
34182646:	50bb      	str	r3, [r7, r2]
34182648:	f857 3009 	ldr.w	r3, [r7, r9]
3418264c:	f023 0308 	bic.w	r3, r3, #8
34182650:	f847 3009 	str.w	r3, [r7, r9]
34182654:	68e3      	ldr	r3, [r4, #12]
34182656:	b12b      	cbz	r3, 34182664 <RCC_PLL_Config+0xc0>
34182658:	f857 3009 	ldr.w	r3, [r7, r9]
3418265c:	f043 030a 	orr.w	r3, r3, #10
34182660:	f847 3009 	str.w	r3, [r7, r9]
34182664:	f857 3009 	ldr.w	r3, [r7, r9]
34182668:	4e3b      	ldr	r6, [pc, #236]	@ (34182758 <RCC_PLL_Config+0x1b4>)
3418266a:	f043 4380 	orr.w	r3, r3, #1073741824	@ 0x40000000
3418266e:	f043 0301 	orr.w	r3, r3, #1
34182672:	f847 3009 	str.w	r3, [r7, r9]
34182676:	f8c6 5800 	str.w	r5, [r6, #2048]	@ 0x800
3418267a:	f7ff fc8d 	bl	34181f98 <HAL_GetTick>
3418267e:	4604      	mov	r4, r0
34182680:	6873      	ldr	r3, [r6, #4]
34182682:	421d      	tst	r5, r3
34182684:	d19e      	bne.n	341825c4 <RCC_PLL_Config+0x20>
34182686:	f7ff fc87 	bl	34181f98 <HAL_GetTick>
3418268a:	1b00      	subs	r0, r0, r4
3418268c:	2801      	cmp	r0, #1
3418268e:	d9f7      	bls.n	34182680 <RCC_PLL_Config+0xdc>
34182690:	2003      	movs	r0, #3
34182692:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34182696:	684b      	ldr	r3, [r1, #4]
34182698:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418269c:	d04e      	beq.n	3418273c <RCC_PLL_Config+0x198>
3418269e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341826a2:	d046      	beq.n	34182732 <RCC_PLL_Config+0x18e>
341826a4:	2b00      	cmp	r3, #0
341826a6:	d03e      	beq.n	34182726 <RCC_PLL_Config+0x182>
341826a8:	f44f 7580 	mov.w	r5, #256	@ 0x100
341826ac:	4b27      	ldr	r3, [pc, #156]	@ (3418274c <RCC_PLL_Config+0x1a8>)
341826ae:	4085      	lsls	r5, r0
341826b0:	601d      	str	r5, [r3, #0]
341826b2:	f7ff fc71 	bl	34181f98 <HAL_GetTick>
341826b6:	f8df 90a0 	ldr.w	r9, [pc, #160]	@ 34182758 <RCC_PLL_Config+0x1b4>
341826ba:	4680      	mov	r8, r0
341826bc:	e005      	b.n	341826ca <RCC_PLL_Config+0x126>
341826be:	f7ff fc6b 	bl	34181f98 <HAL_GetTick>
341826c2:	eba0 0308 	sub.w	r3, r0, r8
341826c6:	2b01      	cmp	r3, #1
341826c8:	d8e2      	bhi.n	34182690 <RCC_PLL_Config+0xec>
341826ca:	f8d9 3004 	ldr.w	r3, [r9, #4]
341826ce:	ea35 0303 	bics.w	r3, r5, r3
341826d2:	d0f4      	beq.n	341826be <RCC_PLL_Config+0x11a>
341826d4:	59bb      	ldr	r3, [r7, r6]
341826d6:	6862      	ldr	r2, [r4, #4]
341826d8:	f023 43f0 	bic.w	r3, r3, #2013265920	@ 0x78000000
341826dc:	4313      	orrs	r3, r2
341826de:	f043 6300 	orr.w	r3, r3, #134217728	@ 0x8000000
341826e2:	51bb      	str	r3, [r7, r6]
341826e4:	e76e      	b.n	341825c4 <RCC_PLL_Config+0x20>
341826e6:	f44f 7480 	mov.w	r4, #256	@ 0x100
341826ea:	f857 3009 	ldr.w	r3, [r7, r9]
341826ee:	4084      	lsls	r4, r0
341826f0:	f023 4380 	bic.w	r3, r3, #1073741824	@ 0x40000000
341826f4:	f847 3009 	str.w	r3, [r7, r9]
341826f8:	4b14      	ldr	r3, [pc, #80]	@ (3418274c <RCC_PLL_Config+0x1a8>)
341826fa:	f8df 805c 	ldr.w	r8, [pc, #92]	@ 34182758 <RCC_PLL_Config+0x1b4>
341826fe:	601c      	str	r4, [r3, #0]
34182700:	f7ff fc4a 	bl	34181f98 <HAL_GetTick>
34182704:	4605      	mov	r5, r0
34182706:	e004      	b.n	34182712 <RCC_PLL_Config+0x16e>
34182708:	f7ff fc46 	bl	34181f98 <HAL_GetTick>
3418270c:	1b43      	subs	r3, r0, r5
3418270e:	2b01      	cmp	r3, #1
34182710:	d8be      	bhi.n	34182690 <RCC_PLL_Config+0xec>
34182712:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182716:	ea34 0303 	bics.w	r3, r4, r3
3418271a:	d0f5      	beq.n	34182708 <RCC_PLL_Config+0x164>
3418271c:	59bb      	ldr	r3, [r7, r6]
3418271e:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
34182722:	51bb      	str	r3, [r7, r6]
34182724:	e74e      	b.n	341825c4 <RCC_PLL_Config+0x20>
34182726:	4b0c      	ldr	r3, [pc, #48]	@ (34182758 <RCC_PLL_Config+0x1b4>)
34182728:	685b      	ldr	r3, [r3, #4]
3418272a:	0719      	lsls	r1, r3, #28
3418272c:	d4bc      	bmi.n	341826a8 <RCC_PLL_Config+0x104>
3418272e:	2001      	movs	r0, #1
34182730:	e749      	b.n	341825c6 <RCC_PLL_Config+0x22>
34182732:	4b09      	ldr	r3, [pc, #36]	@ (34182758 <RCC_PLL_Config+0x1b4>)
34182734:	685b      	ldr	r3, [r3, #4]
34182736:	06db      	lsls	r3, r3, #27
34182738:	d4b6      	bmi.n	341826a8 <RCC_PLL_Config+0x104>
3418273a:	e7f8      	b.n	3418272e <RCC_PLL_Config+0x18a>
3418273c:	4b06      	ldr	r3, [pc, #24]	@ (34182758 <RCC_PLL_Config+0x1b4>)
3418273e:	685b      	ldr	r3, [r3, #4]
34182740:	075a      	lsls	r2, r3, #29
34182742:	d4b1      	bmi.n	341826a8 <RCC_PLL_Config+0x104>
34182744:	e7f3      	b.n	3418272e <RCC_PLL_Config+0x18a>
34182746:	bf00      	nop
34182748:	56028080 	.word	0x56028080
3418274c:	56029000 	.word	0x56029000
34182750:	56028084 	.word	0x56028084
34182754:	8c0000ff 	.word	0x8c0000ff
34182758:	56028000 	.word	0x56028000
3418275c:	56028088 	.word	0x56028088

34182760 <HAL_RCC_OscConfig>:
34182760:	2800      	cmp	r0, #0
34182762:	f000 8291 	beq.w	34182c88 <HAL_RCC_OscConfig+0x528>
34182766:	4b9a      	ldr	r3, [pc, #616]	@ (341829d0 <HAL_RCC_OscConfig+0x270>)
34182768:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418276c:	6a1d      	ldr	r5, [r3, #32]
3418276e:	6a1e      	ldr	r6, [r3, #32]
34182770:	f8d3 7080 	ldr.w	r7, [r3, #128]	@ 0x80
34182774:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34182778:	b083      	sub	sp, #12
3418277a:	f002 48e0 	and.w	r8, r2, #1879048192	@ 0x70000000
3418277e:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
34182782:	4604      	mov	r4, r0
34182784:	f002 4be0 	and.w	fp, r2, #1879048192	@ 0x70000000
34182788:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
3418278c:	685b      	ldr	r3, [r3, #4]
3418278e:	f405 1540 	and.w	r5, r5, #3145728	@ 0x300000
34182792:	9300      	str	r3, [sp, #0]
34182794:	f002 43e0 	and.w	r3, r2, #1879048192	@ 0x70000000
34182798:	9301      	str	r3, [sp, #4]
3418279a:	6803      	ldr	r3, [r0, #0]
3418279c:	f006 5640 	and.w	r6, r6, #805306368	@ 0x30000000
341827a0:	07d9      	lsls	r1, r3, #31
341827a2:	f007 47e0 	and.w	r7, r7, #1879048192	@ 0x70000000
341827a6:	d53c      	bpl.n	34182822 <HAL_RCC_OscConfig+0xc2>
341827a8:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
341827ac:	f000 80dd 	beq.w	3418296a <HAL_RCC_OscConfig+0x20a>
341827b0:	f1b6 5f00 	cmp.w	r6, #536870912	@ 0x20000000
341827b4:	f000 80d9 	beq.w	3418296a <HAL_RCC_OscConfig+0x20a>
341827b8:	f1b7 5f00 	cmp.w	r7, #536870912	@ 0x20000000
341827bc:	f000 80d1 	beq.w	34182962 <HAL_RCC_OscConfig+0x202>
341827c0:	f1b8 5f00 	cmp.w	r8, #536870912	@ 0x20000000
341827c4:	f000 8276 	beq.w	34182cb4 <HAL_RCC_OscConfig+0x554>
341827c8:	f1bb 5f00 	cmp.w	fp, #536870912	@ 0x20000000
341827cc:	f000 82f1 	beq.w	34182db2 <HAL_RCC_OscConfig+0x652>
341827d0:	9b01      	ldr	r3, [sp, #4]
341827d2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341827d6:	f000 82f1 	beq.w	34182dbc <HAL_RCC_OscConfig+0x65c>
341827da:	6863      	ldr	r3, [r4, #4]
341827dc:	2b10      	cmp	r3, #16
341827de:	f000 833e 	beq.w	34182e5e <HAL_RCC_OscConfig+0x6fe>
341827e2:	2b00      	cmp	r3, #0
341827e4:	f040 827c 	bne.w	34182ce0 <HAL_RCC_OscConfig+0x580>
341827e8:	2210      	movs	r2, #16
341827ea:	4b7a      	ldr	r3, [pc, #488]	@ (341829d4 <HAL_RCC_OscConfig+0x274>)
341827ec:	601a      	str	r2, [r3, #0]
341827ee:	4a78      	ldr	r2, [pc, #480]	@ (341829d0 <HAL_RCC_OscConfig+0x270>)
341827f0:	6d53      	ldr	r3, [r2, #84]	@ 0x54
341827f2:	f423 33c0 	bic.w	r3, r3, #98304	@ 0x18000
341827f6:	6553      	str	r3, [r2, #84]	@ 0x54
341827f8:	f7ff fbce 	bl	34181f98 <HAL_GetTick>
341827fc:	6863      	ldr	r3, [r4, #4]
341827fe:	4681      	mov	r9, r0
34182800:	f8df a1cc 	ldr.w	sl, [pc, #460]	@ 341829d0 <HAL_RCC_OscConfig+0x270>
34182804:	2b00      	cmp	r3, #0
34182806:	f000 8266 	beq.w	34182cd6 <HAL_RCC_OscConfig+0x576>
3418280a:	e005      	b.n	34182818 <HAL_RCC_OscConfig+0xb8>
3418280c:	f7ff fbc4 	bl	34181f98 <HAL_GetTick>
34182810:	eba0 0009 	sub.w	r0, r0, r9
34182814:	2864      	cmp	r0, #100	@ 0x64
34182816:	d83c      	bhi.n	34182892 <HAL_RCC_OscConfig+0x132>
34182818:	f8da 3004 	ldr.w	r3, [sl, #4]
3418281c:	06db      	lsls	r3, r3, #27
3418281e:	d5f5      	bpl.n	3418280c <HAL_RCC_OscConfig+0xac>
34182820:	6823      	ldr	r3, [r4, #0]
34182822:	0799      	lsls	r1, r3, #30
34182824:	d439      	bmi.n	3418289a <HAL_RCC_OscConfig+0x13a>
34182826:	06d9      	lsls	r1, r3, #27
34182828:	d553      	bpl.n	341828d2 <HAL_RCC_OscConfig+0x172>
3418282a:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
3418282e:	f000 8189 	beq.w	34182b44 <HAL_RCC_OscConfig+0x3e4>
34182832:	f1b6 5f80 	cmp.w	r6, #268435456	@ 0x10000000
34182836:	f000 8185 	beq.w	34182b44 <HAL_RCC_OscConfig+0x3e4>
3418283a:	f1b7 5f80 	cmp.w	r7, #268435456	@ 0x10000000
3418283e:	f000 817d 	beq.w	34182b3c <HAL_RCC_OscConfig+0x3dc>
34182842:	f1b8 5f80 	cmp.w	r8, #268435456	@ 0x10000000
34182846:	f000 830e 	beq.w	34182e66 <HAL_RCC_OscConfig+0x706>
3418284a:	f1bb 5f80 	cmp.w	fp, #268435456	@ 0x10000000
3418284e:	f000 8288 	beq.w	34182d62 <HAL_RCC_OscConfig+0x602>
34182852:	9a01      	ldr	r2, [sp, #4]
34182854:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34182858:	f000 8288 	beq.w	34182d6c <HAL_RCC_OscConfig+0x60c>
3418285c:	69e3      	ldr	r3, [r4, #28]
3418285e:	2b00      	cmp	r3, #0
34182860:	f000 832c 	beq.w	34182ebc <HAL_RCC_OscConfig+0x75c>
34182864:	2204      	movs	r2, #4
34182866:	4f5a      	ldr	r7, [pc, #360]	@ (341829d0 <HAL_RCC_OscConfig+0x270>)
34182868:	6a21      	ldr	r1, [r4, #32]
3418286a:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
3418286c:	f423 7300 	bic.w	r3, r3, #512	@ 0x200
34182870:	430b      	orrs	r3, r1
34182872:	647b      	str	r3, [r7, #68]	@ 0x44
34182874:	f8c7 2800 	str.w	r2, [r7, #2048]	@ 0x800
34182878:	f7ff fb8e 	bl	34181f98 <HAL_GetTick>
3418287c:	4680      	mov	r8, r0
3418287e:	687b      	ldr	r3, [r7, #4]
34182880:	075a      	lsls	r2, r3, #29
34182882:	f100 8329 	bmi.w	34182ed8 <HAL_RCC_OscConfig+0x778>
34182886:	f7ff fb87 	bl	34181f98 <HAL_GetTick>
3418288a:	eba0 0308 	sub.w	r3, r0, r8
3418288e:	2b01      	cmp	r3, #1
34182890:	d9f5      	bls.n	3418287e <HAL_RCC_OscConfig+0x11e>
34182892:	2003      	movs	r0, #3
34182894:	b003      	add	sp, #12
34182896:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418289a:	b13d      	cbz	r5, 341828ac <HAL_RCC_OscConfig+0x14c>
3418289c:	b136      	cbz	r6, 341828ac <HAL_RCC_OscConfig+0x14c>
3418289e:	2f00      	cmp	r7, #0
341828a0:	f040 81bd 	bne.w	34182c1e <HAL_RCC_OscConfig+0x4be>
341828a4:	9a00      	ldr	r2, [sp, #0]
341828a6:	05d2      	lsls	r2, r2, #23
341828a8:	f140 81b9 	bpl.w	34182c1e <HAL_RCC_OscConfig+0x4be>
341828ac:	68e2      	ldr	r2, [r4, #12]
341828ae:	2a00      	cmp	r2, #0
341828b0:	d05d      	beq.n	3418296e <HAL_RCC_OscConfig+0x20e>
341828b2:	4947      	ldr	r1, [pc, #284]	@ (341829d0 <HAL_RCC_OscConfig+0x270>)
341828b4:	6920      	ldr	r0, [r4, #16]
341828b6:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
341828b8:	f422 72c0 	bic.w	r2, r2, #384	@ 0x180
341828bc:	4302      	orrs	r2, r0
341828be:	648a      	str	r2, [r1, #72]	@ 0x48
341828c0:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
341828c2:	6960      	ldr	r0, [r4, #20]
341828c4:	f422 02fe 	bic.w	r2, r2, #8323072	@ 0x7f0000
341828c8:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
341828cc:	648a      	str	r2, [r1, #72]	@ 0x48
341828ce:	06d9      	lsls	r1, r3, #27
341828d0:	d4ab      	bmi.n	3418282a <HAL_RCC_OscConfig+0xca>
341828d2:	071f      	lsls	r7, r3, #28
341828d4:	d516      	bpl.n	34182904 <HAL_RCC_OscConfig+0x1a4>
341828d6:	69a3      	ldr	r3, [r4, #24]
341828d8:	2b00      	cmp	r3, #0
341828da:	f000 81d7 	beq.w	34182c8c <HAL_RCC_OscConfig+0x52c>
341828de:	2301      	movs	r3, #1
341828e0:	f8df 80ec 	ldr.w	r8, [pc, #236]	@ 341829d0 <HAL_RCC_OscConfig+0x270>
341828e4:	f8c8 3800 	str.w	r3, [r8, #2048]	@ 0x800
341828e8:	f7ff fb56 	bl	34181f98 <HAL_GetTick>
341828ec:	4607      	mov	r7, r0
341828ee:	e004      	b.n	341828fa <HAL_RCC_OscConfig+0x19a>
341828f0:	f7ff fb52 	bl	34181f98 <HAL_GetTick>
341828f4:	1bc0      	subs	r0, r0, r7
341828f6:	2801      	cmp	r0, #1
341828f8:	d8cb      	bhi.n	34182892 <HAL_RCC_OscConfig+0x132>
341828fa:	f8d8 3004 	ldr.w	r3, [r8, #4]
341828fe:	07d8      	lsls	r0, r3, #31
34182900:	d5f6      	bpl.n	341828f0 <HAL_RCC_OscConfig+0x190>
34182902:	6823      	ldr	r3, [r4, #0]
34182904:	075a      	lsls	r2, r3, #29
34182906:	d536      	bpl.n	34182976 <HAL_RCC_OscConfig+0x216>
34182908:	68a3      	ldr	r3, [r4, #8]
3418290a:	2b02      	cmp	r3, #2
3418290c:	f000 824d 	beq.w	34182daa <HAL_RCC_OscConfig+0x64a>
34182910:	2b00      	cmp	r3, #0
34182912:	f000 8168 	beq.w	34182be6 <HAL_RCC_OscConfig+0x486>
34182916:	f248 0202 	movw	r2, #32770	@ 0x8002
3418291a:	4293      	cmp	r3, r2
3418291c:	f000 82eb 	beq.w	34182ef6 <HAL_RCC_OscConfig+0x796>
34182920:	4a2d      	ldr	r2, [pc, #180]	@ (341829d8 <HAL_RCC_OscConfig+0x278>)
34182922:	2102      	movs	r1, #2
34182924:	4293      	cmp	r3, r2
34182926:	f000 82f3 	beq.w	34182f10 <HAL_RCC_OscConfig+0x7b0>
3418292a:	4a2a      	ldr	r2, [pc, #168]	@ (341829d4 <HAL_RCC_OscConfig+0x274>)
3418292c:	4b28      	ldr	r3, [pc, #160]	@ (341829d0 <HAL_RCC_OscConfig+0x270>)
3418292e:	6011      	str	r1, [r2, #0]
34182930:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182932:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
34182936:	641a      	str	r2, [r3, #64]	@ 0x40
34182938:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
3418293a:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
3418293e:	641a      	str	r2, [r3, #64]	@ 0x40
34182940:	f7ff fb2a 	bl	34181f98 <HAL_GetTick>
34182944:	4607      	mov	r7, r0
34182946:	f8df 8088 	ldr.w	r8, [pc, #136]	@ 341829d0 <HAL_RCC_OscConfig+0x270>
3418294a:	f8d8 3004 	ldr.w	r3, [r8, #4]
3418294e:	079b      	lsls	r3, r3, #30
34182950:	d411      	bmi.n	34182976 <HAL_RCC_OscConfig+0x216>
34182952:	f7ff fb21 	bl	34181f98 <HAL_GetTick>
34182956:	f241 3388 	movw	r3, #5000	@ 0x1388
3418295a:	1bc0      	subs	r0, r0, r7
3418295c:	4298      	cmp	r0, r3
3418295e:	d9f4      	bls.n	3418294a <HAL_RCC_OscConfig+0x1ea>
34182960:	e797      	b.n	34182892 <HAL_RCC_OscConfig+0x132>
34182962:	9b00      	ldr	r3, [sp, #0]
34182964:	05da      	lsls	r2, r3, #23
34182966:	f57f af2b 	bpl.w	341827c0 <HAL_RCC_OscConfig+0x60>
3418296a:	6863      	ldr	r3, [r4, #4]
3418296c:	b9a3      	cbnz	r3, 34182998 <HAL_RCC_OscConfig+0x238>
3418296e:	2001      	movs	r0, #1
34182970:	b003      	add	sp, #12
34182972:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34182976:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
34182978:	bb82      	cbnz	r2, 341829dc <HAL_RCC_OscConfig+0x27c>
3418297a:	6c62      	ldr	r2, [r4, #68]	@ 0x44
3418297c:	2a00      	cmp	r2, #0
3418297e:	d161      	bne.n	34182a44 <HAL_RCC_OscConfig+0x2e4>
34182980:	6e22      	ldr	r2, [r4, #96]	@ 0x60
34182982:	2a00      	cmp	r2, #0
34182984:	f040 809c 	bne.w	34182ac0 <HAL_RCC_OscConfig+0x360>
34182988:	6fe2      	ldr	r2, [r4, #124]	@ 0x7c
3418298a:	2a00      	cmp	r2, #0
3418298c:	f040 80ea 	bne.w	34182b64 <HAL_RCC_OscConfig+0x404>
34182990:	2000      	movs	r0, #0
34182992:	b003      	add	sp, #12
34182994:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34182998:	f7ff fafe 	bl	34181f98 <HAL_GetTick>
3418299c:	f8df a030 	ldr.w	sl, [pc, #48]	@ 341829d0 <HAL_RCC_OscConfig+0x270>
341829a0:	4681      	mov	r9, r0
341829a2:	e006      	b.n	341829b2 <HAL_RCC_OscConfig+0x252>
341829a4:	f7ff faf8 	bl	34181f98 <HAL_GetTick>
341829a8:	eba0 0009 	sub.w	r0, r0, r9
341829ac:	2864      	cmp	r0, #100	@ 0x64
341829ae:	f63f af70 	bhi.w	34182892 <HAL_RCC_OscConfig+0x132>
341829b2:	f8da 3004 	ldr.w	r3, [sl, #4]
341829b6:	06da      	lsls	r2, r3, #27
341829b8:	d5f4      	bpl.n	341829a4 <HAL_RCC_OscConfig+0x244>
341829ba:	f7ff faed 	bl	34181f98 <HAL_GetTick>
341829be:	4681      	mov	r9, r0
341829c0:	f7ff faea 	bl	34181f98 <HAL_GetTick>
341829c4:	eba0 0009 	sub.w	r0, r0, r9
341829c8:	2801      	cmp	r0, #1
341829ca:	d9f9      	bls.n	341829c0 <HAL_RCC_OscConfig+0x260>
341829cc:	e728      	b.n	34182820 <HAL_RCC_OscConfig+0xc0>
341829ce:	bf00      	nop
341829d0:	56028000 	.word	0x56028000
341829d4:	56029000 	.word	0x56029000
341829d8:	00018002 	.word	0x00018002
341829dc:	4fb8      	ldr	r7, [pc, #736]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
341829de:	6ba3      	ldr	r3, [r4, #56]	@ 0x38
341829e0:	6b20      	ldr	r0, [r4, #48]	@ 0x30
341829e2:	f8d7 1080 	ldr.w	r1, [r7, #128]	@ 0x80
341829e6:	021b      	lsls	r3, r3, #8
341829e8:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
341829ec:	6ae0      	ldr	r0, [r4, #44]	@ 0x2c
341829ee:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
341829f2:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
341829f6:	4303      	orrs	r3, r0
341829f8:	4299      	cmp	r1, r3
341829fa:	f000 81e4 	beq.w	34182dc6 <HAL_RCC_OscConfig+0x666>
341829fe:	4bb0      	ldr	r3, [pc, #704]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182a00:	685b      	ldr	r3, [r3, #4]
34182a02:	4baf      	ldr	r3, [pc, #700]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182a04:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182a08:	f8d3 10c4 	ldr.w	r1, [r3, #196]	@ 0xc4
34182a0c:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182a10:	f8d3 00d8 	ldr.w	r0, [r3, #216]	@ 0xd8
34182a14:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182a18:	f000 81ad 	beq.w	34182d76 <HAL_RCC_OscConfig+0x616>
34182a1c:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182a20:	d108      	bne.n	34182a34 <HAL_RCC_OscConfig+0x2d4>
34182a22:	f012 5f40 	tst.w	r2, #805306368	@ 0x30000000
34182a26:	d0a2      	beq.n	3418296e <HAL_RCC_OscConfig+0x20e>
34182a28:	f010 5f40 	tst.w	r0, #805306368	@ 0x30000000
34182a2c:	d09f      	beq.n	3418296e <HAL_RCC_OscConfig+0x20e>
34182a2e:	f013 5f40 	tst.w	r3, #805306368	@ 0x30000000
34182a32:	d09c      	beq.n	3418296e <HAL_RCC_OscConfig+0x20e>
34182a34:	2000      	movs	r0, #0
34182a36:	f104 0128 	add.w	r1, r4, #40	@ 0x28
34182a3a:	f7ff fdb3 	bl	341825a4 <RCC_PLL_Config>
34182a3e:	2800      	cmp	r0, #0
34182a40:	d09b      	beq.n	3418297a <HAL_RCC_OscConfig+0x21a>
34182a42:	e794      	b.n	3418296e <HAL_RCC_OscConfig+0x20e>
34182a44:	4f9e      	ldr	r7, [pc, #632]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182a46:	6d63      	ldr	r3, [r4, #84]	@ 0x54
34182a48:	6ce0      	ldr	r0, [r4, #76]	@ 0x4c
34182a4a:	f8d7 1090 	ldr.w	r1, [r7, #144]	@ 0x90
34182a4e:	021b      	lsls	r3, r3, #8
34182a50:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182a54:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34182a56:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182a5a:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182a5e:	4303      	orrs	r3, r0
34182a60:	4299      	cmp	r1, r3
34182a62:	f000 81d6 	beq.w	34182e12 <HAL_RCC_OscConfig+0x6b2>
34182a66:	4b96      	ldr	r3, [pc, #600]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182a68:	685b      	ldr	r3, [r3, #4]
34182a6a:	4b95      	ldr	r3, [pc, #596]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182a6c:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182a70:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182a74:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182a78:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182a7c:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182a80:	f000 817e 	beq.w	34182d80 <HAL_RCC_OscConfig+0x620>
34182a84:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182a88:	d111      	bne.n	34182aae <HAL_RCC_OscConfig+0x34e>
34182a8a:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182a8e:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34182a92:	f43f af6c 	beq.w	3418296e <HAL_RCC_OscConfig+0x20e>
34182a96:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182a9a:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
34182a9e:	f43f af66 	beq.w	3418296e <HAL_RCC_OscConfig+0x20e>
34182aa2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182aa6:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34182aaa:	f43f af60 	beq.w	3418296e <HAL_RCC_OscConfig+0x20e>
34182aae:	2001      	movs	r0, #1
34182ab0:	f104 0144 	add.w	r1, r4, #68	@ 0x44
34182ab4:	f7ff fd76 	bl	341825a4 <RCC_PLL_Config>
34182ab8:	2800      	cmp	r0, #0
34182aba:	f43f af61 	beq.w	34182980 <HAL_RCC_OscConfig+0x220>
34182abe:	e756      	b.n	3418296e <HAL_RCC_OscConfig+0x20e>
34182ac0:	4f7f      	ldr	r7, [pc, #508]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182ac2:	6f23      	ldr	r3, [r4, #112]	@ 0x70
34182ac4:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
34182ac6:	f8d7 10a0 	ldr.w	r1, [r7, #160]	@ 0xa0
34182aca:	021b      	lsls	r3, r3, #8
34182acc:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182ad0:	6e60      	ldr	r0, [r4, #100]	@ 0x64
34182ad2:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182ad6:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182ada:	4303      	orrs	r3, r0
34182adc:	4299      	cmp	r1, r3
34182ade:	f000 81c7 	beq.w	34182e70 <HAL_RCC_OscConfig+0x710>
34182ae2:	4b77      	ldr	r3, [pc, #476]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182ae4:	685b      	ldr	r3, [r3, #4]
34182ae6:	4b76      	ldr	r3, [pc, #472]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182ae8:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182aec:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182af0:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182af4:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182af8:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182afc:	f000 8147 	beq.w	34182d8e <HAL_RCC_OscConfig+0x62e>
34182b00:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182b04:	d111      	bne.n	34182b2a <HAL_RCC_OscConfig+0x3ca>
34182b06:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182b0a:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
34182b0e:	f43f af2e 	beq.w	3418296e <HAL_RCC_OscConfig+0x20e>
34182b12:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182b16:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34182b1a:	f43f af28 	beq.w	3418296e <HAL_RCC_OscConfig+0x20e>
34182b1e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182b22:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34182b26:	f43f af22 	beq.w	3418296e <HAL_RCC_OscConfig+0x20e>
34182b2a:	2002      	movs	r0, #2
34182b2c:	f104 0160 	add.w	r1, r4, #96	@ 0x60
34182b30:	f7ff fd38 	bl	341825a4 <RCC_PLL_Config>
34182b34:	2800      	cmp	r0, #0
34182b36:	f43f af27 	beq.w	34182988 <HAL_RCC_OscConfig+0x228>
34182b3a:	e718      	b.n	3418296e <HAL_RCC_OscConfig+0x20e>
34182b3c:	9a00      	ldr	r2, [sp, #0]
34182b3e:	05d2      	lsls	r2, r2, #23
34182b40:	f57f ae7f 	bpl.w	34182842 <HAL_RCC_OscConfig+0xe2>
34182b44:	69e2      	ldr	r2, [r4, #28]
34182b46:	2a00      	cmp	r2, #0
34182b48:	f43f af11 	beq.w	3418296e <HAL_RCC_OscConfig+0x20e>
34182b4c:	495c      	ldr	r1, [pc, #368]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182b4e:	6a60      	ldr	r0, [r4, #36]	@ 0x24
34182b50:	6c4a      	ldr	r2, [r1, #68]	@ 0x44
34182b52:	071f      	lsls	r7, r3, #28
34182b54:	f422 12f8 	bic.w	r2, r2, #2031616	@ 0x1f0000
34182b58:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34182b5c:	644a      	str	r2, [r1, #68]	@ 0x44
34182b5e:	f57f aed1 	bpl.w	34182904 <HAL_RCC_OscConfig+0x1a4>
34182b62:	e6b8      	b.n	341828d6 <HAL_RCC_OscConfig+0x176>
34182b64:	4f56      	ldr	r7, [pc, #344]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182b66:	f8d4 308c 	ldr.w	r3, [r4, #140]	@ 0x8c
34182b6a:	f8d4 0084 	ldr.w	r0, [r4, #132]	@ 0x84
34182b6e:	f8d7 10b0 	ldr.w	r1, [r7, #176]	@ 0xb0
34182b72:	021b      	lsls	r3, r3, #8
34182b74:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182b78:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
34182b7c:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182b80:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182b84:	4303      	orrs	r3, r0
34182b86:	4299      	cmp	r1, r3
34182b88:	f000 80bc 	beq.w	34182d04 <HAL_RCC_OscConfig+0x5a4>
34182b8c:	4b4c      	ldr	r3, [pc, #304]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182b8e:	685b      	ldr	r3, [r3, #4]
34182b90:	4b4b      	ldr	r3, [pc, #300]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182b92:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182b96:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182b9a:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182b9e:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182ba2:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182ba6:	f000 80f9 	beq.w	34182d9c <HAL_RCC_OscConfig+0x63c>
34182baa:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182bae:	d111      	bne.n	34182bd4 <HAL_RCC_OscConfig+0x474>
34182bb0:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182bb4:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
34182bb8:	f43f aed9 	beq.w	3418296e <HAL_RCC_OscConfig+0x20e>
34182bbc:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182bc0:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182bc4:	f43f aed3 	beq.w	3418296e <HAL_RCC_OscConfig+0x20e>
34182bc8:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182bcc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182bd0:	f43f aecd 	beq.w	3418296e <HAL_RCC_OscConfig+0x20e>
34182bd4:	2003      	movs	r0, #3
34182bd6:	f104 017c 	add.w	r1, r4, #124	@ 0x7c
34182bda:	f7ff fce3 	bl	341825a4 <RCC_PLL_Config>
34182bde:	3800      	subs	r0, #0
34182be0:	bf18      	it	ne
34182be2:	2001      	movne	r0, #1
34182be4:	e6c4      	b.n	34182970 <HAL_RCC_OscConfig+0x210>
34182be6:	2202      	movs	r2, #2
34182be8:	4b36      	ldr	r3, [pc, #216]	@ (34182cc4 <HAL_RCC_OscConfig+0x564>)
34182bea:	4f35      	ldr	r7, [pc, #212]	@ (34182cc0 <HAL_RCC_OscConfig+0x560>)
34182bec:	601a      	str	r2, [r3, #0]
34182bee:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182bf0:	f423 3380 	bic.w	r3, r3, #65536	@ 0x10000
34182bf4:	643b      	str	r3, [r7, #64]	@ 0x40
34182bf6:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182bf8:	f423 4300 	bic.w	r3, r3, #32768	@ 0x8000
34182bfc:	643b      	str	r3, [r7, #64]	@ 0x40
34182bfe:	f7ff f9cb 	bl	34181f98 <HAL_GetTick>
34182c02:	4680      	mov	r8, r0
34182c04:	687b      	ldr	r3, [r7, #4]
34182c06:	0798      	lsls	r0, r3, #30
34182c08:	f57f aeb5 	bpl.w	34182976 <HAL_RCC_OscConfig+0x216>
34182c0c:	f7ff f9c4 	bl	34181f98 <HAL_GetTick>
34182c10:	f241 3388 	movw	r3, #5000	@ 0x1388
34182c14:	eba0 0008 	sub.w	r0, r0, r8
34182c18:	4298      	cmp	r0, r3
34182c1a:	d9f3      	bls.n	34182c04 <HAL_RCC_OscConfig+0x4a4>
34182c1c:	e639      	b.n	34182892 <HAL_RCC_OscConfig+0x132>
34182c1e:	f1b8 0f00 	cmp.w	r8, #0
34182c22:	f000 8099 	beq.w	34182d58 <HAL_RCC_OscConfig+0x5f8>
34182c26:	f1bb 0f00 	cmp.w	fp, #0
34182c2a:	d103      	bne.n	34182c34 <HAL_RCC_OscConfig+0x4d4>
34182c2c:	9a00      	ldr	r2, [sp, #0]
34182c2e:	0551      	lsls	r1, r2, #21
34182c30:	f53f ae3c 	bmi.w	341828ac <HAL_RCC_OscConfig+0x14c>
34182c34:	9a01      	ldr	r2, [sp, #4]
34182c36:	b91a      	cbnz	r2, 34182c40 <HAL_RCC_OscConfig+0x4e0>
34182c38:	9a00      	ldr	r2, [sp, #0]
34182c3a:	0512      	lsls	r2, r2, #20
34182c3c:	f53f ae36 	bmi.w	341828ac <HAL_RCC_OscConfig+0x14c>
34182c40:	68e3      	ldr	r3, [r4, #12]
34182c42:	2b00      	cmp	r3, #0
34182c44:	f000 8170 	beq.w	34182f28 <HAL_RCC_OscConfig+0x7c8>
34182c48:	2308      	movs	r3, #8
34182c4a:	f8df 9074 	ldr.w	r9, [pc, #116]	@ 34182cc0 <HAL_RCC_OscConfig+0x560>
34182c4e:	f8c9 3800 	str.w	r3, [r9, #2048]	@ 0x800
34182c52:	f7ff f9a1 	bl	34181f98 <HAL_GetTick>
34182c56:	4682      	mov	sl, r0
34182c58:	f8d9 3004 	ldr.w	r3, [r9, #4]
34182c5c:	071b      	lsls	r3, r3, #28
34182c5e:	f140 8171 	bpl.w	34182f44 <HAL_RCC_OscConfig+0x7e4>
34182c62:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
34182c66:	6922      	ldr	r2, [r4, #16]
34182c68:	f423 73c0 	bic.w	r3, r3, #384	@ 0x180
34182c6c:	4313      	orrs	r3, r2
34182c6e:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182c72:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
34182c76:	6962      	ldr	r2, [r4, #20]
34182c78:	f423 03fe 	bic.w	r3, r3, #8323072	@ 0x7f0000
34182c7c:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182c80:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182c84:	6823      	ldr	r3, [r4, #0]
34182c86:	e5ce      	b.n	34182826 <HAL_RCC_OscConfig+0xc6>
34182c88:	2001      	movs	r0, #1
34182c8a:	4770      	bx	lr
34182c8c:	2201      	movs	r2, #1
34182c8e:	4b0d      	ldr	r3, [pc, #52]	@ (34182cc4 <HAL_RCC_OscConfig+0x564>)
34182c90:	f8df 802c 	ldr.w	r8, [pc, #44]	@ 34182cc0 <HAL_RCC_OscConfig+0x560>
34182c94:	601a      	str	r2, [r3, #0]
34182c96:	f7ff f97f 	bl	34181f98 <HAL_GetTick>
34182c9a:	4607      	mov	r7, r0
34182c9c:	e005      	b.n	34182caa <HAL_RCC_OscConfig+0x54a>
34182c9e:	f7ff f97b 	bl	34181f98 <HAL_GetTick>
34182ca2:	1bc0      	subs	r0, r0, r7
34182ca4:	2801      	cmp	r0, #1
34182ca6:	f63f adf4 	bhi.w	34182892 <HAL_RCC_OscConfig+0x132>
34182caa:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182cae:	07d9      	lsls	r1, r3, #31
34182cb0:	d4f5      	bmi.n	34182c9e <HAL_RCC_OscConfig+0x53e>
34182cb2:	e626      	b.n	34182902 <HAL_RCC_OscConfig+0x1a2>
34182cb4:	9b00      	ldr	r3, [sp, #0]
34182cb6:	059b      	lsls	r3, r3, #22
34182cb8:	f53f ae57 	bmi.w	3418296a <HAL_RCC_OscConfig+0x20a>
34182cbc:	e584      	b.n	341827c8 <HAL_RCC_OscConfig+0x68>
34182cbe:	bf00      	nop
34182cc0:	56028000 	.word	0x56028000
34182cc4:	56029000 	.word	0x56029000
34182cc8:	f7ff f966 	bl	34181f98 <HAL_GetTick>
34182ccc:	eba0 0009 	sub.w	r0, r0, r9
34182cd0:	2864      	cmp	r0, #100	@ 0x64
34182cd2:	f63f adde 	bhi.w	34182892 <HAL_RCC_OscConfig+0x132>
34182cd6:	f8da 3004 	ldr.w	r3, [sl, #4]
34182cda:	06d8      	lsls	r0, r3, #27
34182cdc:	d4f4      	bmi.n	34182cc8 <HAL_RCC_OscConfig+0x568>
34182cde:	e59f      	b.n	34182820 <HAL_RCC_OscConfig+0xc0>
34182ce0:	f248 0210 	movw	r2, #32784	@ 0x8010
34182ce4:	4293      	cmp	r3, r2
34182ce6:	f000 813c 	beq.w	34182f62 <HAL_RCC_OscConfig+0x802>
34182cea:	4aaf      	ldr	r2, [pc, #700]	@ (34182fa8 <HAL_RCC_OscConfig+0x848>)
34182cec:	4293      	cmp	r3, r2
34182cee:	f47f ad7b 	bne.w	341827e8 <HAL_RCC_OscConfig+0x88>
34182cf2:	2110      	movs	r1, #16
34182cf4:	4bad      	ldr	r3, [pc, #692]	@ (34182fac <HAL_RCC_OscConfig+0x84c>)
34182cf6:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182cf8:	f442 32c0 	orr.w	r2, r2, #98304	@ 0x18000
34182cfc:	655a      	str	r2, [r3, #84]	@ 0x54
34182cfe:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182d02:	e579      	b.n	341827f8 <HAL_RCC_OscConfig+0x98>
34182d04:	f8d7 30b4 	ldr.w	r3, [r7, #180]	@ 0xb4
34182d08:	f8d4 1088 	ldr.w	r1, [r4, #136]	@ 0x88
34182d0c:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182d10:	428b      	cmp	r3, r1
34182d12:	f47f af3b 	bne.w	34182b8c <HAL_RCC_OscConfig+0x42c>
34182d16:	f8d4 3094 	ldr.w	r3, [r4, #148]	@ 0x94
34182d1a:	f8d7 10b8 	ldr.w	r1, [r7, #184]	@ 0xb8
34182d1e:	f8d4 0090 	ldr.w	r0, [r4, #144]	@ 0x90
34182d22:	061b      	lsls	r3, r3, #24
34182d24:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182d28:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182d2c:	4299      	cmp	r1, r3
34182d2e:	f47f af2d 	bne.w	34182b8c <HAL_RCC_OscConfig+0x42c>
34182d32:	687b      	ldr	r3, [r7, #4]
34182d34:	0518      	lsls	r0, r3, #20
34182d36:	f100 818d 	bmi.w	34183054 <HAL_RCC_OscConfig+0x8f4>
34182d3a:	f8d7 30b0 	ldr.w	r3, [r7, #176]	@ 0xb0
34182d3e:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182d42:	687b      	ldr	r3, [r7, #4]
34182d44:	f040 8166 	bne.w	34183014 <HAL_RCC_OscConfig+0x8b4>
34182d48:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34182d4c:	f040 81be 	bne.w	341830cc <HAL_RCC_OscConfig+0x96c>
34182d50:	2a01      	cmp	r2, #1
34182d52:	f43f ae1d 	beq.w	34182990 <HAL_RCC_OscConfig+0x230>
34182d56:	e71b      	b.n	34182b90 <HAL_RCC_OscConfig+0x430>
34182d58:	9a00      	ldr	r2, [sp, #0]
34182d5a:	0590      	lsls	r0, r2, #22
34182d5c:	f53f ada6 	bmi.w	341828ac <HAL_RCC_OscConfig+0x14c>
34182d60:	e761      	b.n	34182c26 <HAL_RCC_OscConfig+0x4c6>
34182d62:	9a00      	ldr	r2, [sp, #0]
34182d64:	0550      	lsls	r0, r2, #21
34182d66:	f53f aeed 	bmi.w	34182b44 <HAL_RCC_OscConfig+0x3e4>
34182d6a:	e572      	b.n	34182852 <HAL_RCC_OscConfig+0xf2>
34182d6c:	9a00      	ldr	r2, [sp, #0]
34182d6e:	0511      	lsls	r1, r2, #20
34182d70:	f57f ad74 	bpl.w	3418285c <HAL_RCC_OscConfig+0xfc>
34182d74:	e6e6      	b.n	34182b44 <HAL_RCC_OscConfig+0x3e4>
34182d76:	f011 5f40 	tst.w	r1, #805306368	@ 0x30000000
34182d7a:	f47f ae4f 	bne.w	34182a1c <HAL_RCC_OscConfig+0x2bc>
34182d7e:	e5f6      	b.n	3418296e <HAL_RCC_OscConfig+0x20e>
34182d80:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182d84:	f1b0 5f80 	cmp.w	r0, #268435456	@ 0x10000000
34182d88:	f47f ae7c 	bne.w	34182a84 <HAL_RCC_OscConfig+0x324>
34182d8c:	e5ef      	b.n	3418296e <HAL_RCC_OscConfig+0x20e>
34182d8e:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182d92:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34182d96:	f47f aeb3 	bne.w	34182b00 <HAL_RCC_OscConfig+0x3a0>
34182d9a:	e5e8      	b.n	3418296e <HAL_RCC_OscConfig+0x20e>
34182d9c:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182da0:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34182da4:	f47f af01 	bne.w	34182baa <HAL_RCC_OscConfig+0x44a>
34182da8:	e5e1      	b.n	3418296e <HAL_RCC_OscConfig+0x20e>
34182daa:	4a80      	ldr	r2, [pc, #512]	@ (34182fac <HAL_RCC_OscConfig+0x84c>)
34182dac:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182db0:	e5c6      	b.n	34182940 <HAL_RCC_OscConfig+0x1e0>
34182db2:	9b00      	ldr	r3, [sp, #0]
34182db4:	0558      	lsls	r0, r3, #21
34182db6:	f53f add8 	bmi.w	3418296a <HAL_RCC_OscConfig+0x20a>
34182dba:	e509      	b.n	341827d0 <HAL_RCC_OscConfig+0x70>
34182dbc:	9b00      	ldr	r3, [sp, #0]
34182dbe:	0519      	lsls	r1, r3, #20
34182dc0:	f57f ad0b 	bpl.w	341827da <HAL_RCC_OscConfig+0x7a>
34182dc4:	e5d1      	b.n	3418296a <HAL_RCC_OscConfig+0x20a>
34182dc6:	f8d7 3084 	ldr.w	r3, [r7, #132]	@ 0x84
34182dca:	6b61      	ldr	r1, [r4, #52]	@ 0x34
34182dcc:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182dd0:	428b      	cmp	r3, r1
34182dd2:	f47f ae14 	bne.w	341829fe <HAL_RCC_OscConfig+0x29e>
34182dd6:	6c23      	ldr	r3, [r4, #64]	@ 0x40
34182dd8:	f8d7 1088 	ldr.w	r1, [r7, #136]	@ 0x88
34182ddc:	6be0      	ldr	r0, [r4, #60]	@ 0x3c
34182dde:	061b      	lsls	r3, r3, #24
34182de0:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182de4:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182de8:	4299      	cmp	r1, r3
34182dea:	f47f ae08 	bne.w	341829fe <HAL_RCC_OscConfig+0x29e>
34182dee:	687b      	ldr	r3, [r7, #4]
34182df0:	05d9      	lsls	r1, r3, #23
34182df2:	f100 80f0 	bmi.w	34182fd6 <HAL_RCC_OscConfig+0x876>
34182df6:	f8d7 3080 	ldr.w	r3, [r7, #128]	@ 0x80
34182dfa:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182dfe:	687b      	ldr	r3, [r7, #4]
34182e00:	f040 80e3 	bne.w	34182fca <HAL_RCC_OscConfig+0x86a>
34182e04:	05d8      	lsls	r0, r3, #23
34182e06:	f100 8149 	bmi.w	3418309c <HAL_RCC_OscConfig+0x93c>
34182e0a:	2a01      	cmp	r2, #1
34182e0c:	f43f adb5 	beq.w	3418297a <HAL_RCC_OscConfig+0x21a>
34182e10:	e5f7      	b.n	34182a02 <HAL_RCC_OscConfig+0x2a2>
34182e12:	f8d7 3094 	ldr.w	r3, [r7, #148]	@ 0x94
34182e16:	6d21      	ldr	r1, [r4, #80]	@ 0x50
34182e18:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182e1c:	428b      	cmp	r3, r1
34182e1e:	f47f ae22 	bne.w	34182a66 <HAL_RCC_OscConfig+0x306>
34182e22:	6de3      	ldr	r3, [r4, #92]	@ 0x5c
34182e24:	f8d7 1098 	ldr.w	r1, [r7, #152]	@ 0x98
34182e28:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34182e2a:	061b      	lsls	r3, r3, #24
34182e2c:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182e30:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182e34:	4299      	cmp	r1, r3
34182e36:	f47f ae16 	bne.w	34182a66 <HAL_RCC_OscConfig+0x306>
34182e3a:	687b      	ldr	r3, [r7, #4]
34182e3c:	059b      	lsls	r3, r3, #22
34182e3e:	f100 80a4 	bmi.w	34182f8a <HAL_RCC_OscConfig+0x82a>
34182e42:	f8d7 3090 	ldr.w	r3, [r7, #144]	@ 0x90
34182e46:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182e4a:	687b      	ldr	r3, [r7, #4]
34182e4c:	f040 8096 	bne.w	34182f7c <HAL_RCC_OscConfig+0x81c>
34182e50:	059f      	lsls	r7, r3, #22
34182e52:	f100 811c 	bmi.w	3418308e <HAL_RCC_OscConfig+0x92e>
34182e56:	2a01      	cmp	r2, #1
34182e58:	f43f ad92 	beq.w	34182980 <HAL_RCC_OscConfig+0x220>
34182e5c:	e605      	b.n	34182a6a <HAL_RCC_OscConfig+0x30a>
34182e5e:	4a53      	ldr	r2, [pc, #332]	@ (34182fac <HAL_RCC_OscConfig+0x84c>)
34182e60:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182e64:	e4c8      	b.n	341827f8 <HAL_RCC_OscConfig+0x98>
34182e66:	9a00      	ldr	r2, [sp, #0]
34182e68:	0597      	lsls	r7, r2, #22
34182e6a:	f53f ae6b 	bmi.w	34182b44 <HAL_RCC_OscConfig+0x3e4>
34182e6e:	e4ec      	b.n	3418284a <HAL_RCC_OscConfig+0xea>
34182e70:	f8d7 30a4 	ldr.w	r3, [r7, #164]	@ 0xa4
34182e74:	6ee1      	ldr	r1, [r4, #108]	@ 0x6c
34182e76:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182e7a:	428b      	cmp	r3, r1
34182e7c:	f47f ae31 	bne.w	34182ae2 <HAL_RCC_OscConfig+0x382>
34182e80:	6fa3      	ldr	r3, [r4, #120]	@ 0x78
34182e82:	f8d7 10a8 	ldr.w	r1, [r7, #168]	@ 0xa8
34182e86:	6f60      	ldr	r0, [r4, #116]	@ 0x74
34182e88:	061b      	lsls	r3, r3, #24
34182e8a:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182e8e:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182e92:	4299      	cmp	r1, r3
34182e94:	f47f ae25 	bne.w	34182ae2 <HAL_RCC_OscConfig+0x382>
34182e98:	687b      	ldr	r3, [r7, #4]
34182e9a:	055b      	lsls	r3, r3, #21
34182e9c:	f100 80c1 	bmi.w	34183022 <HAL_RCC_OscConfig+0x8c2>
34182ea0:	f8d7 30a0 	ldr.w	r3, [r7, #160]	@ 0xa0
34182ea4:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182ea8:	687b      	ldr	r3, [r7, #4]
34182eaa:	f040 80ad 	bne.w	34183008 <HAL_RCC_OscConfig+0x8a8>
34182eae:	055f      	lsls	r7, r3, #21
34182eb0:	f100 80ef 	bmi.w	34183092 <HAL_RCC_OscConfig+0x932>
34182eb4:	2a01      	cmp	r2, #1
34182eb6:	f43f ad67 	beq.w	34182988 <HAL_RCC_OscConfig+0x228>
34182eba:	e614      	b.n	34182ae6 <HAL_RCC_OscConfig+0x386>
34182ebc:	2204      	movs	r2, #4
34182ebe:	4b3c      	ldr	r3, [pc, #240]	@ (34182fb0 <HAL_RCC_OscConfig+0x850>)
34182ec0:	f8df 80e8 	ldr.w	r8, [pc, #232]	@ 34182fac <HAL_RCC_OscConfig+0x84c>
34182ec4:	601a      	str	r2, [r3, #0]
34182ec6:	f7ff f867 	bl	34181f98 <HAL_GetTick>
34182eca:	4607      	mov	r7, r0
34182ecc:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182ed0:	075b      	lsls	r3, r3, #29
34182ed2:	d40a      	bmi.n	34182eea <HAL_RCC_OscConfig+0x78a>
34182ed4:	6823      	ldr	r3, [r4, #0]
34182ed6:	e4fc      	b.n	341828d2 <HAL_RCC_OscConfig+0x172>
34182ed8:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
34182eda:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34182edc:	f423 13f8 	bic.w	r3, r3, #2031616	@ 0x1f0000
34182ee0:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182ee4:	647b      	str	r3, [r7, #68]	@ 0x44
34182ee6:	6823      	ldr	r3, [r4, #0]
34182ee8:	e4f3      	b.n	341828d2 <HAL_RCC_OscConfig+0x172>
34182eea:	f7ff f855 	bl	34181f98 <HAL_GetTick>
34182eee:	1bc3      	subs	r3, r0, r7
34182ef0:	2b01      	cmp	r3, #1
34182ef2:	d9eb      	bls.n	34182ecc <HAL_RCC_OscConfig+0x76c>
34182ef4:	e4cd      	b.n	34182892 <HAL_RCC_OscConfig+0x132>
34182ef6:	2102      	movs	r1, #2
34182ef8:	4b2c      	ldr	r3, [pc, #176]	@ (34182fac <HAL_RCC_OscConfig+0x84c>)
34182efa:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182efc:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182f00:	641a      	str	r2, [r3, #64]	@ 0x40
34182f02:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182f04:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182f08:	641a      	str	r2, [r3, #64]	@ 0x40
34182f0a:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182f0e:	e517      	b.n	34182940 <HAL_RCC_OscConfig+0x1e0>
34182f10:	4b26      	ldr	r3, [pc, #152]	@ (34182fac <HAL_RCC_OscConfig+0x84c>)
34182f12:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182f14:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182f18:	641a      	str	r2, [r3, #64]	@ 0x40
34182f1a:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182f1c:	f442 3280 	orr.w	r2, r2, #65536	@ 0x10000
34182f20:	641a      	str	r2, [r3, #64]	@ 0x40
34182f22:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182f26:	e50b      	b.n	34182940 <HAL_RCC_OscConfig+0x1e0>
34182f28:	2208      	movs	r2, #8
34182f2a:	4b21      	ldr	r3, [pc, #132]	@ (34182fb0 <HAL_RCC_OscConfig+0x850>)
34182f2c:	f8df a07c 	ldr.w	sl, [pc, #124]	@ 34182fac <HAL_RCC_OscConfig+0x84c>
34182f30:	601a      	str	r2, [r3, #0]
34182f32:	f7ff f831 	bl	34181f98 <HAL_GetTick>
34182f36:	4681      	mov	r9, r0
34182f38:	f8da 3004 	ldr.w	r3, [sl, #4]
34182f3c:	0718      	lsls	r0, r3, #28
34182f3e:	d409      	bmi.n	34182f54 <HAL_RCC_OscConfig+0x7f4>
34182f40:	6823      	ldr	r3, [r4, #0]
34182f42:	e470      	b.n	34182826 <HAL_RCC_OscConfig+0xc6>
34182f44:	f7ff f828 	bl	34181f98 <HAL_GetTick>
34182f48:	eba0 030a 	sub.w	r3, r0, sl
34182f4c:	2b01      	cmp	r3, #1
34182f4e:	f67f ae83 	bls.w	34182c58 <HAL_RCC_OscConfig+0x4f8>
34182f52:	e49e      	b.n	34182892 <HAL_RCC_OscConfig+0x132>
34182f54:	f7ff f820 	bl	34181f98 <HAL_GetTick>
34182f58:	eba0 0309 	sub.w	r3, r0, r9
34182f5c:	2b01      	cmp	r3, #1
34182f5e:	d9eb      	bls.n	34182f38 <HAL_RCC_OscConfig+0x7d8>
34182f60:	e497      	b.n	34182892 <HAL_RCC_OscConfig+0x132>
34182f62:	2110      	movs	r1, #16
34182f64:	4b11      	ldr	r3, [pc, #68]	@ (34182fac <HAL_RCC_OscConfig+0x84c>)
34182f66:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182f68:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182f6c:	655a      	str	r2, [r3, #84]	@ 0x54
34182f6e:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182f70:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182f74:	655a      	str	r2, [r3, #84]	@ 0x54
34182f76:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182f7a:	e43d      	b.n	341827f8 <HAL_RCC_OscConfig+0x98>
34182f7c:	0598      	lsls	r0, r3, #22
34182f7e:	f100 8081 	bmi.w	34183084 <HAL_RCC_OscConfig+0x924>
34182f82:	2a03      	cmp	r2, #3
34182f84:	f43f acfc 	beq.w	34182980 <HAL_RCC_OscConfig+0x220>
34182f88:	e56f      	b.n	34182a6a <HAL_RCC_OscConfig+0x30a>
34182f8a:	687b      	ldr	r3, [r7, #4]
34182f8c:	0599      	lsls	r1, r3, #22
34182f8e:	f100 808a 	bmi.w	341830a6 <HAL_RCC_OscConfig+0x946>
34182f92:	2a02      	cmp	r2, #2
34182f94:	f47f ad69 	bne.w	34182a6a <HAL_RCC_OscConfig+0x30a>
34182f98:	f44f 7300 	mov.w	r3, #512	@ 0x200
34182f9c:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182fa0:	f7fe fffa 	bl	34181f98 <HAL_GetTick>
34182fa4:	4680      	mov	r8, r0
34182fa6:	e00c      	b.n	34182fc2 <HAL_RCC_OscConfig+0x862>
34182fa8:	00018010 	.word	0x00018010
34182fac:	56028000 	.word	0x56028000
34182fb0:	56029000 	.word	0x56029000
34182fb4:	f7fe fff0 	bl	34181f98 <HAL_GetTick>
34182fb8:	eba0 0008 	sub.w	r0, r0, r8
34182fbc:	2801      	cmp	r0, #1
34182fbe:	f63f acd6 	bhi.w	3418296e <HAL_RCC_OscConfig+0x20e>
34182fc2:	687b      	ldr	r3, [r7, #4]
34182fc4:	059a      	lsls	r2, r3, #22
34182fc6:	d5f5      	bpl.n	34182fb4 <HAL_RCC_OscConfig+0x854>
34182fc8:	e4da      	b.n	34182980 <HAL_RCC_OscConfig+0x220>
34182fca:	05d9      	lsls	r1, r3, #23
34182fcc:	d46d      	bmi.n	341830aa <HAL_RCC_OscConfig+0x94a>
34182fce:	2a03      	cmp	r2, #3
34182fd0:	f43f acd3 	beq.w	3418297a <HAL_RCC_OscConfig+0x21a>
34182fd4:	e515      	b.n	34182a02 <HAL_RCC_OscConfig+0x2a2>
34182fd6:	687b      	ldr	r3, [r7, #4]
34182fd8:	05db      	lsls	r3, r3, #23
34182fda:	d468      	bmi.n	341830ae <HAL_RCC_OscConfig+0x94e>
34182fdc:	2a02      	cmp	r2, #2
34182fde:	f47f ad10 	bne.w	34182a02 <HAL_RCC_OscConfig+0x2a2>
34182fe2:	f44f 7380 	mov.w	r3, #256	@ 0x100
34182fe6:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182fea:	f7fe ffd5 	bl	34181f98 <HAL_GetTick>
34182fee:	4680      	mov	r8, r0
34182ff0:	e006      	b.n	34183000 <HAL_RCC_OscConfig+0x8a0>
34182ff2:	f7fe ffd1 	bl	34181f98 <HAL_GetTick>
34182ff6:	eba0 0008 	sub.w	r0, r0, r8
34182ffa:	2801      	cmp	r0, #1
34182ffc:	f63f acb7 	bhi.w	3418296e <HAL_RCC_OscConfig+0x20e>
34183000:	687b      	ldr	r3, [r7, #4]
34183002:	05da      	lsls	r2, r3, #23
34183004:	d5f5      	bpl.n	34182ff2 <HAL_RCC_OscConfig+0x892>
34183006:	e4b8      	b.n	3418297a <HAL_RCC_OscConfig+0x21a>
34183008:	0558      	lsls	r0, r3, #21
3418300a:	d452      	bmi.n	341830b2 <HAL_RCC_OscConfig+0x952>
3418300c:	2a03      	cmp	r2, #3
3418300e:	f43f acbb 	beq.w	34182988 <HAL_RCC_OscConfig+0x228>
34183012:	e568      	b.n	34182ae6 <HAL_RCC_OscConfig+0x386>
34183014:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34183018:	d14f      	bne.n	341830ba <HAL_RCC_OscConfig+0x95a>
3418301a:	2a03      	cmp	r2, #3
3418301c:	f43f acb8 	beq.w	34182990 <HAL_RCC_OscConfig+0x230>
34183020:	e5b6      	b.n	34182b90 <HAL_RCC_OscConfig+0x430>
34183022:	687b      	ldr	r3, [r7, #4]
34183024:	0559      	lsls	r1, r3, #21
34183026:	d446      	bmi.n	341830b6 <HAL_RCC_OscConfig+0x956>
34183028:	2a02      	cmp	r2, #2
3418302a:	f47f ad5c 	bne.w	34182ae6 <HAL_RCC_OscConfig+0x386>
3418302e:	f44f 6380 	mov.w	r3, #1024	@ 0x400
34183032:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34183036:	f7fe ffaf 	bl	34181f98 <HAL_GetTick>
3418303a:	4680      	mov	r8, r0
3418303c:	e006      	b.n	3418304c <HAL_RCC_OscConfig+0x8ec>
3418303e:	f7fe ffab 	bl	34181f98 <HAL_GetTick>
34183042:	eba0 0008 	sub.w	r0, r0, r8
34183046:	2801      	cmp	r0, #1
34183048:	f63f ac91 	bhi.w	3418296e <HAL_RCC_OscConfig+0x20e>
3418304c:	687b      	ldr	r3, [r7, #4]
3418304e:	055b      	lsls	r3, r3, #21
34183050:	d5f5      	bpl.n	3418303e <HAL_RCC_OscConfig+0x8de>
34183052:	e499      	b.n	34182988 <HAL_RCC_OscConfig+0x228>
34183054:	687b      	ldr	r3, [r7, #4]
34183056:	0519      	lsls	r1, r3, #20
34183058:	d436      	bmi.n	341830c8 <HAL_RCC_OscConfig+0x968>
3418305a:	2a02      	cmp	r2, #2
3418305c:	f47f ad98 	bne.w	34182b90 <HAL_RCC_OscConfig+0x430>
34183060:	f44f 6300 	mov.w	r3, #2048	@ 0x800
34183064:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34183068:	f7fe ff96 	bl	34181f98 <HAL_GetTick>
3418306c:	4604      	mov	r4, r0
3418306e:	e005      	b.n	3418307c <HAL_RCC_OscConfig+0x91c>
34183070:	f7fe ff92 	bl	34181f98 <HAL_GetTick>
34183074:	1b00      	subs	r0, r0, r4
34183076:	2801      	cmp	r0, #1
34183078:	f63f ac79 	bhi.w	3418296e <HAL_RCC_OscConfig+0x20e>
3418307c:	687b      	ldr	r3, [r7, #4]
3418307e:	051b      	lsls	r3, r3, #20
34183080:	d5f6      	bpl.n	34183070 <HAL_RCC_OscConfig+0x910>
34183082:	e485      	b.n	34182990 <HAL_RCC_OscConfig+0x230>
34183084:	2303      	movs	r3, #3
34183086:	429a      	cmp	r2, r3
34183088:	f43f ac7a 	beq.w	34182980 <HAL_RCC_OscConfig+0x220>
3418308c:	e4ed      	b.n	34182a6a <HAL_RCC_OscConfig+0x30a>
3418308e:	2301      	movs	r3, #1
34183090:	e7f9      	b.n	34183086 <HAL_RCC_OscConfig+0x926>
34183092:	2301      	movs	r3, #1
34183094:	429a      	cmp	r2, r3
34183096:	f43f ac77 	beq.w	34182988 <HAL_RCC_OscConfig+0x228>
3418309a:	e524      	b.n	34182ae6 <HAL_RCC_OscConfig+0x386>
3418309c:	2301      	movs	r3, #1
3418309e:	429a      	cmp	r2, r3
341830a0:	f43f ac6b 	beq.w	3418297a <HAL_RCC_OscConfig+0x21a>
341830a4:	e4ad      	b.n	34182a02 <HAL_RCC_OscConfig+0x2a2>
341830a6:	2302      	movs	r3, #2
341830a8:	e7ed      	b.n	34183086 <HAL_RCC_OscConfig+0x926>
341830aa:	2303      	movs	r3, #3
341830ac:	e7f7      	b.n	3418309e <HAL_RCC_OscConfig+0x93e>
341830ae:	2302      	movs	r3, #2
341830b0:	e7f5      	b.n	3418309e <HAL_RCC_OscConfig+0x93e>
341830b2:	2303      	movs	r3, #3
341830b4:	e7ee      	b.n	34183094 <HAL_RCC_OscConfig+0x934>
341830b6:	2302      	movs	r3, #2
341830b8:	e7ec      	b.n	34183094 <HAL_RCC_OscConfig+0x934>
341830ba:	2303      	movs	r3, #3
341830bc:	429a      	cmp	r2, r3
341830be:	f04f 0000 	mov.w	r0, #0
341830c2:	f43f ac55 	beq.w	34182970 <HAL_RCC_OscConfig+0x210>
341830c6:	e563      	b.n	34182b90 <HAL_RCC_OscConfig+0x430>
341830c8:	2302      	movs	r3, #2
341830ca:	e7f7      	b.n	341830bc <HAL_RCC_OscConfig+0x95c>
341830cc:	2301      	movs	r3, #1
341830ce:	e7f5      	b.n	341830bc <HAL_RCC_OscConfig+0x95c>

341830d0 <HAL_RCC_GetCpuClockFreq>:
341830d0:	4a22      	ldr	r2, [pc, #136]	@ (3418315c <HAL_RCC_GetCpuClockFreq+0x8c>)
341830d2:	6a13      	ldr	r3, [r2, #32]
341830d4:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341830d8:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341830dc:	d01e      	beq.n	3418311c <HAL_RCC_GetCpuClockFreq+0x4c>
341830de:	d805      	bhi.n	341830ec <HAL_RCC_GetCpuClockFreq+0x1c>
341830e0:	b1f3      	cbz	r3, 34183120 <HAL_RCC_GetCpuClockFreq+0x50>
341830e2:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341830e4:	059b      	lsls	r3, r3, #22
341830e6:	d523      	bpl.n	34183130 <HAL_RCC_GetCpuClockFreq+0x60>
341830e8:	481d      	ldr	r0, [pc, #116]	@ (34183160 <HAL_RCC_GetCpuClockFreq+0x90>)
341830ea:	4770      	bx	lr
341830ec:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
341830f0:	d11c      	bne.n	3418312c <HAL_RCC_GetCpuClockFreq+0x5c>
341830f2:	f8d2 00c4 	ldr.w	r0, [r2, #196]	@ 0xc4
341830f6:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
341830fa:	f3c0 4007 	ubfx	r0, r0, #16, #8
341830fe:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34183102:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34183106:	b510      	push	{r4, lr}
34183108:	f100 0401 	add.w	r4, r0, #1
3418310c:	d01a      	beq.n	34183144 <HAL_RCC_GetCpuClockFreq+0x74>
3418310e:	d811      	bhi.n	34183134 <HAL_RCC_GetCpuClockFreq+0x64>
34183110:	b1fb      	cbz	r3, 34183152 <HAL_RCC_GetCpuClockFreq+0x82>
34183112:	f002 fae3 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34183116:	fbb0 f0f4 	udiv	r0, r0, r4
3418311a:	bd10      	pop	{r4, pc}
3418311c:	4811      	ldr	r0, [pc, #68]	@ (34183164 <HAL_RCC_GetCpuClockFreq+0x94>)
3418311e:	4770      	bx	lr
34183120:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34183122:	4811      	ldr	r0, [pc, #68]	@ (34183168 <HAL_RCC_GetCpuClockFreq+0x98>)
34183124:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34183128:	40d8      	lsrs	r0, r3
3418312a:	4770      	bx	lr
3418312c:	2000      	movs	r0, #0
3418312e:	4770      	bx	lr
34183130:	480e      	ldr	r0, [pc, #56]	@ (3418316c <HAL_RCC_GetCpuClockFreq+0x9c>)
34183132:	4770      	bx	lr
34183134:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34183138:	d109      	bne.n	3418314e <HAL_RCC_GetCpuClockFreq+0x7e>
3418313a:	f002 fc43 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
3418313e:	fbb0 f0f4 	udiv	r0, r0, r4
34183142:	bd10      	pop	{r4, pc}
34183144:	f002 fb84 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34183148:	fbb0 f0f4 	udiv	r0, r0, r4
3418314c:	bd10      	pop	{r4, pc}
3418314e:	2000      	movs	r0, #0
34183150:	bd10      	pop	{r4, pc}
34183152:	f002 fa09 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34183156:	fbb0 f0f4 	udiv	r0, r0, r4
3418315a:	bd10      	pop	{r4, pc}
3418315c:	56028000 	.word	0x56028000
34183160:	00f42400 	.word	0x00f42400
34183164:	02dc6c00 	.word	0x02dc6c00
34183168:	03d09000 	.word	0x03d09000
3418316c:	003d0900 	.word	0x003d0900

34183170 <HAL_RCC_ClockConfig>:
34183170:	2800      	cmp	r0, #0
34183172:	f000 811b 	beq.w	341833ac <HAL_RCC_ClockConfig+0x23c>
34183176:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418317a:	6803      	ldr	r3, [r0, #0]
3418317c:	4604      	mov	r4, r0
3418317e:	f013 0108 	ands.w	r1, r3, #8
34183182:	d00b      	beq.n	3418319c <HAL_RCC_ClockConfig+0x2c>
34183184:	4896      	ldr	r0, [pc, #600]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
34183186:	6925      	ldr	r5, [r4, #16]
34183188:	6a42      	ldr	r2, [r0, #36]	@ 0x24
3418318a:	f002 0207 	and.w	r2, r2, #7
3418318e:	4295      	cmp	r5, r2
34183190:	d904      	bls.n	3418319c <HAL_RCC_ClockConfig+0x2c>
34183192:	6a42      	ldr	r2, [r0, #36]	@ 0x24
34183194:	f022 0207 	bic.w	r2, r2, #7
34183198:	432a      	orrs	r2, r5
3418319a:	6242      	str	r2, [r0, #36]	@ 0x24
3418319c:	f013 0010 	ands.w	r0, r3, #16
341831a0:	d00b      	beq.n	341831ba <HAL_RCC_ClockConfig+0x4a>
341831a2:	4d8f      	ldr	r5, [pc, #572]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
341831a4:	6966      	ldr	r6, [r4, #20]
341831a6:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
341831a8:	f002 0270 	and.w	r2, r2, #112	@ 0x70
341831ac:	4296      	cmp	r6, r2
341831ae:	d904      	bls.n	341831ba <HAL_RCC_ClockConfig+0x4a>
341831b0:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
341831b2:	f022 0270 	bic.w	r2, r2, #112	@ 0x70
341831b6:	4332      	orrs	r2, r6
341831b8:	626a      	str	r2, [r5, #36]	@ 0x24
341831ba:	f013 0520 	ands.w	r5, r3, #32
341831be:	d00b      	beq.n	341831d8 <HAL_RCC_ClockConfig+0x68>
341831c0:	4e87      	ldr	r6, [pc, #540]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
341831c2:	69a7      	ldr	r7, [r4, #24]
341831c4:	6a72      	ldr	r2, [r6, #36]	@ 0x24
341831c6:	f402 42e0 	and.w	r2, r2, #28672	@ 0x7000
341831ca:	4297      	cmp	r7, r2
341831cc:	d904      	bls.n	341831d8 <HAL_RCC_ClockConfig+0x68>
341831ce:	6a72      	ldr	r2, [r6, #36]	@ 0x24
341831d0:	f422 42e0 	bic.w	r2, r2, #28672	@ 0x7000
341831d4:	433a      	orrs	r2, r7
341831d6:	6272      	str	r2, [r6, #36]	@ 0x24
341831d8:	f013 0640 	ands.w	r6, r3, #64	@ 0x40
341831dc:	d00d      	beq.n	341831fa <HAL_RCC_ClockConfig+0x8a>
341831de:	4f80      	ldr	r7, [pc, #512]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
341831e0:	f8d4 c01c 	ldr.w	ip, [r4, #28]
341831e4:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341831e6:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
341831ea:	4594      	cmp	ip, r2
341831ec:	d905      	bls.n	341831fa <HAL_RCC_ClockConfig+0x8a>
341831ee:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341831f0:	f422 22e0 	bic.w	r2, r2, #458752	@ 0x70000
341831f4:	ea42 020c 	orr.w	r2, r2, ip
341831f8:	627a      	str	r2, [r7, #36]	@ 0x24
341831fa:	075f      	lsls	r7, r3, #29
341831fc:	d53e      	bpl.n	3418327c <HAL_RCC_ClockConfig+0x10c>
341831fe:	4f78      	ldr	r7, [pc, #480]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
34183200:	f8d4 c00c 	ldr.w	ip, [r4, #12]
34183204:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34183206:	f402 02e0 	and.w	r2, r2, #7340032	@ 0x700000
3418320a:	4594      	cmp	ip, r2
3418320c:	d905      	bls.n	3418321a <HAL_RCC_ClockConfig+0xaa>
3418320e:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34183210:	f422 02e0 	bic.w	r2, r2, #7340032	@ 0x700000
34183214:	ea42 020c 	orr.w	r2, r2, ip
34183218:	627a      	str	r2, [r7, #36]	@ 0x24
3418321a:	07df      	lsls	r7, r3, #31
3418321c:	d46c      	bmi.n	341832f8 <HAL_RCC_ClockConfig+0x188>
3418321e:	079b      	lsls	r3, r3, #30
34183220:	f140 80a2 	bpl.w	34183368 <HAL_RCC_ClockConfig+0x1f8>
34183224:	68a6      	ldr	r6, [r4, #8]
34183226:	f1b6 7f00 	cmp.w	r6, #33554432	@ 0x2000000
3418322a:	f000 80ac 	beq.w	34183386 <HAL_RCC_ClockConfig+0x216>
3418322e:	f1b6 7f40 	cmp.w	r6, #50331648	@ 0x3000000
34183232:	f000 80db 	beq.w	341833ec <HAL_RCC_ClockConfig+0x27c>
34183236:	4b6a      	ldr	r3, [pc, #424]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
34183238:	685b      	ldr	r3, [r3, #4]
3418323a:	2e00      	cmp	r6, #0
3418323c:	f040 80b8 	bne.w	341833b0 <HAL_RCC_ClockConfig+0x240>
34183240:	0718      	lsls	r0, r3, #28
34183242:	f140 80a5 	bpl.w	34183390 <HAL_RCC_ClockConfig+0x220>
34183246:	4d66      	ldr	r5, [pc, #408]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
34183248:	f241 3788 	movw	r7, #5000	@ 0x1388
3418324c:	6a2b      	ldr	r3, [r5, #32]
3418324e:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
34183252:	4333      	orrs	r3, r6
34183254:	622b      	str	r3, [r5, #32]
34183256:	f7fe fe9f 	bl	34181f98 <HAL_GetTick>
3418325a:	4606      	mov	r6, r0
3418325c:	e005      	b.n	3418326a <HAL_RCC_ClockConfig+0xfa>
3418325e:	f7fe fe9b 	bl	34181f98 <HAL_GetTick>
34183262:	1b80      	subs	r0, r0, r6
34183264:	42b8      	cmp	r0, r7
34183266:	f200 8099 	bhi.w	3418339c <HAL_RCC_ClockConfig+0x22c>
3418326a:	6a2b      	ldr	r3, [r5, #32]
3418326c:	68a2      	ldr	r2, [r4, #8]
3418326e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34183272:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
34183276:	d1f2      	bne.n	3418325e <HAL_RCC_ClockConfig+0xee>
34183278:	6823      	ldr	r3, [r4, #0]
3418327a:	e06b      	b.n	34183354 <HAL_RCC_ClockConfig+0x1e4>
3418327c:	07da      	lsls	r2, r3, #31
3418327e:	d43b      	bmi.n	341832f8 <HAL_RCC_ClockConfig+0x188>
34183280:	079b      	lsls	r3, r3, #30
34183282:	d4cf      	bmi.n	34183224 <HAL_RCC_ClockConfig+0xb4>
34183284:	b159      	cbz	r1, 3418329e <HAL_RCC_ClockConfig+0x12e>
34183286:	4a56      	ldr	r2, [pc, #344]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
34183288:	6921      	ldr	r1, [r4, #16]
3418328a:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418328c:	f003 0307 	and.w	r3, r3, #7
34183290:	4299      	cmp	r1, r3
34183292:	d204      	bcs.n	3418329e <HAL_RCC_ClockConfig+0x12e>
34183294:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183296:	f023 0307 	bic.w	r3, r3, #7
3418329a:	430b      	orrs	r3, r1
3418329c:	6253      	str	r3, [r2, #36]	@ 0x24
3418329e:	b158      	cbz	r0, 341832b8 <HAL_RCC_ClockConfig+0x148>
341832a0:	4a4f      	ldr	r2, [pc, #316]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
341832a2:	6961      	ldr	r1, [r4, #20]
341832a4:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341832a6:	f003 0370 	and.w	r3, r3, #112	@ 0x70
341832aa:	4299      	cmp	r1, r3
341832ac:	d204      	bcs.n	341832b8 <HAL_RCC_ClockConfig+0x148>
341832ae:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341832b0:	f023 0370 	bic.w	r3, r3, #112	@ 0x70
341832b4:	430b      	orrs	r3, r1
341832b6:	6253      	str	r3, [r2, #36]	@ 0x24
341832b8:	b15d      	cbz	r5, 341832d2 <HAL_RCC_ClockConfig+0x162>
341832ba:	4a49      	ldr	r2, [pc, #292]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
341832bc:	69a1      	ldr	r1, [r4, #24]
341832be:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341832c0:	f403 43e0 	and.w	r3, r3, #28672	@ 0x7000
341832c4:	4299      	cmp	r1, r3
341832c6:	d204      	bcs.n	341832d2 <HAL_RCC_ClockConfig+0x162>
341832c8:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341832ca:	f423 43e0 	bic.w	r3, r3, #28672	@ 0x7000
341832ce:	430b      	orrs	r3, r1
341832d0:	6253      	str	r3, [r2, #36]	@ 0x24
341832d2:	b15e      	cbz	r6, 341832ec <HAL_RCC_ClockConfig+0x17c>
341832d4:	4a42      	ldr	r2, [pc, #264]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
341832d6:	69e1      	ldr	r1, [r4, #28]
341832d8:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341832da:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
341832de:	4299      	cmp	r1, r3
341832e0:	d204      	bcs.n	341832ec <HAL_RCC_ClockConfig+0x17c>
341832e2:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341832e4:	f423 23e0 	bic.w	r3, r3, #458752	@ 0x70000
341832e8:	430b      	orrs	r3, r1
341832ea:	6253      	str	r3, [r2, #36]	@ 0x24
341832ec:	4b3d      	ldr	r3, [pc, #244]	@ (341833e4 <HAL_RCC_ClockConfig+0x274>)
341832ee:	6818      	ldr	r0, [r3, #0]
341832f0:	e8bd 43f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
341832f4:	f7fe be0c 	b.w	34181f10 <HAL_InitTick>
341832f8:	6866      	ldr	r6, [r4, #4]
341832fa:	f5b6 3f00 	cmp.w	r6, #131072	@ 0x20000
341832fe:	d050      	beq.n	341833a2 <HAL_RCC_ClockConfig+0x232>
34183300:	f5b6 3f40 	cmp.w	r6, #196608	@ 0x30000
34183304:	d057      	beq.n	341833b6 <HAL_RCC_ClockConfig+0x246>
34183306:	4b36      	ldr	r3, [pc, #216]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
34183308:	f5b6 3f80 	cmp.w	r6, #65536	@ 0x10000
3418330c:	685b      	ldr	r3, [r3, #4]
3418330e:	d042      	beq.n	34183396 <HAL_RCC_ClockConfig+0x226>
34183310:	071f      	lsls	r7, r3, #28
34183312:	d53d      	bpl.n	34183390 <HAL_RCC_ClockConfig+0x220>
34183314:	4d32      	ldr	r5, [pc, #200]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
34183316:	f241 3788 	movw	r7, #5000	@ 0x1388
3418331a:	6a2b      	ldr	r3, [r5, #32]
3418331c:	f423 3340 	bic.w	r3, r3, #196608	@ 0x30000
34183320:	4333      	orrs	r3, r6
34183322:	622b      	str	r3, [r5, #32]
34183324:	f7fe fe38 	bl	34181f98 <HAL_GetTick>
34183328:	4606      	mov	r6, r0
3418332a:	e004      	b.n	34183336 <HAL_RCC_ClockConfig+0x1c6>
3418332c:	f7fe fe34 	bl	34181f98 <HAL_GetTick>
34183330:	1b80      	subs	r0, r0, r6
34183332:	42b8      	cmp	r0, r7
34183334:	d832      	bhi.n	3418339c <HAL_RCC_ClockConfig+0x22c>
34183336:	6a2b      	ldr	r3, [r5, #32]
34183338:	6862      	ldr	r2, [r4, #4]
3418333a:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
3418333e:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
34183342:	d1f3      	bne.n	3418332c <HAL_RCC_ClockConfig+0x1bc>
34183344:	f7ff fec4 	bl	341830d0 <HAL_RCC_GetCpuClockFreq>
34183348:	6823      	ldr	r3, [r4, #0]
3418334a:	4a27      	ldr	r2, [pc, #156]	@ (341833e8 <HAL_RCC_ClockConfig+0x278>)
3418334c:	079e      	lsls	r6, r3, #30
3418334e:	6010      	str	r0, [r2, #0]
34183350:	f53f af68 	bmi.w	34183224 <HAL_RCC_ClockConfig+0xb4>
34183354:	075a      	lsls	r2, r3, #29
34183356:	f003 0108 	and.w	r1, r3, #8
3418335a:	f003 0010 	and.w	r0, r3, #16
3418335e:	f003 0520 	and.w	r5, r3, #32
34183362:	f003 0640 	and.w	r6, r3, #64	@ 0x40
34183366:	d58d      	bpl.n	34183284 <HAL_RCC_ClockConfig+0x114>
34183368:	4a1d      	ldr	r2, [pc, #116]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
3418336a:	68e7      	ldr	r7, [r4, #12]
3418336c:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418336e:	f403 03e0 	and.w	r3, r3, #7340032	@ 0x700000
34183372:	429f      	cmp	r7, r3
34183374:	d286      	bcs.n	34183284 <HAL_RCC_ClockConfig+0x114>
34183376:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183378:	f423 03e0 	bic.w	r3, r3, #7340032	@ 0x700000
3418337c:	433b      	orrs	r3, r7
3418337e:	6253      	str	r3, [r2, #36]	@ 0x24
34183380:	2900      	cmp	r1, #0
34183382:	d08c      	beq.n	3418329e <HAL_RCC_ClockConfig+0x12e>
34183384:	e77f      	b.n	34183286 <HAL_RCC_ClockConfig+0x116>
34183386:	4b16      	ldr	r3, [pc, #88]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
34183388:	685b      	ldr	r3, [r3, #4]
3418338a:	06dd      	lsls	r5, r3, #27
3418338c:	f53f af5b 	bmi.w	34183246 <HAL_RCC_ClockConfig+0xd6>
34183390:	2001      	movs	r0, #1
34183392:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34183396:	075b      	lsls	r3, r3, #29
34183398:	d4bc      	bmi.n	34183314 <HAL_RCC_ClockConfig+0x1a4>
3418339a:	e7f9      	b.n	34183390 <HAL_RCC_ClockConfig+0x220>
3418339c:	2003      	movs	r0, #3
3418339e:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341833a2:	4b0f      	ldr	r3, [pc, #60]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
341833a4:	685b      	ldr	r3, [r3, #4]
341833a6:	06da      	lsls	r2, r3, #27
341833a8:	d4b4      	bmi.n	34183314 <HAL_RCC_ClockConfig+0x1a4>
341833aa:	e7f1      	b.n	34183390 <HAL_RCC_ClockConfig+0x220>
341833ac:	2001      	movs	r0, #1
341833ae:	4770      	bx	lr
341833b0:	0759      	lsls	r1, r3, #29
341833b2:	d5ed      	bpl.n	34183390 <HAL_RCC_ClockConfig+0x220>
341833b4:	e747      	b.n	34183246 <HAL_RCC_ClockConfig+0xd6>
341833b6:	4f0a      	ldr	r7, [pc, #40]	@ (341833e0 <HAL_RCC_ClockConfig+0x270>)
341833b8:	6a25      	ldr	r5, [r4, #32]
341833ba:	f8d7 00c4 	ldr.w	r0, [r7, #196]	@ 0xc4
341833be:	4629      	mov	r1, r5
341833c0:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
341833c4:	f7ff f888 	bl	341824d8 <RCC_IC_CheckPLLSources>
341833c8:	2801      	cmp	r0, #1
341833ca:	d1e1      	bne.n	34183390 <HAL_RCC_ClockConfig+0x220>
341833cc:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341833ce:	3b01      	subs	r3, #1
341833d0:	ea45 4503 	orr.w	r5, r5, r3, lsl #16
341833d4:	f8c7 50c4 	str.w	r5, [r7, #196]	@ 0xc4
341833d8:	f8c7 0a40 	str.w	r0, [r7, #2624]	@ 0xa40
341833dc:	e79a      	b.n	34183314 <HAL_RCC_ClockConfig+0x1a4>
341833de:	bf00      	nop
341833e0:	56028000 	.word	0x56028000
341833e4:	341c380c 	.word	0x341c380c
341833e8:	341c3810 	.word	0x341c3810
341833ec:	4d1b      	ldr	r5, [pc, #108]	@ (3418345c <HAL_RCC_ClockConfig+0x2ec>)
341833ee:	6aa7      	ldr	r7, [r4, #40]	@ 0x28
341833f0:	f8d5 00c8 	ldr.w	r0, [r5, #200]	@ 0xc8
341833f4:	4639      	mov	r1, r7
341833f6:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
341833fa:	f7ff f86d 	bl	341824d8 <RCC_IC_CheckPLLSources>
341833fe:	2801      	cmp	r0, #1
34183400:	d1c6      	bne.n	34183390 <HAL_RCC_ClockConfig+0x220>
34183402:	f8d5 00d8 	ldr.w	r0, [r5, #216]	@ 0xd8
34183406:	f8d4 8030 	ldr.w	r8, [r4, #48]	@ 0x30
3418340a:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
3418340e:	4641      	mov	r1, r8
34183410:	f7ff f862 	bl	341824d8 <RCC_IC_CheckPLLSources>
34183414:	2801      	cmp	r0, #1
34183416:	d1bb      	bne.n	34183390 <HAL_RCC_ClockConfig+0x220>
34183418:	f8d5 00ec 	ldr.w	r0, [r5, #236]	@ 0xec
3418341c:	f8d4 9038 	ldr.w	r9, [r4, #56]	@ 0x38
34183420:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34183424:	4649      	mov	r1, r9
34183426:	f7ff f857 	bl	341824d8 <RCC_IC_CheckPLLSources>
3418342a:	2801      	cmp	r0, #1
3418342c:	d1b0      	bne.n	34183390 <HAL_RCC_ClockConfig+0x220>
3418342e:	f240 4222 	movw	r2, #1058	@ 0x422
34183432:	6ae3      	ldr	r3, [r4, #44]	@ 0x2c
34183434:	3b01      	subs	r3, #1
34183436:	ea47 4703 	orr.w	r7, r7, r3, lsl #16
3418343a:	f8c5 70c8 	str.w	r7, [r5, #200]	@ 0xc8
3418343e:	6b63      	ldr	r3, [r4, #52]	@ 0x34
34183440:	3b01      	subs	r3, #1
34183442:	ea48 4303 	orr.w	r3, r8, r3, lsl #16
34183446:	f8c5 30d8 	str.w	r3, [r5, #216]	@ 0xd8
3418344a:	6be3      	ldr	r3, [r4, #60]	@ 0x3c
3418344c:	3b01      	subs	r3, #1
3418344e:	ea49 4303 	orr.w	r3, r9, r3, lsl #16
34183452:	f8c5 30ec 	str.w	r3, [r5, #236]	@ 0xec
34183456:	f8c5 2a40 	str.w	r2, [r5, #2624]	@ 0xa40
3418345a:	e6f4      	b.n	34183246 <HAL_RCC_ClockConfig+0xd6>
3418345c:	56028000 	.word	0x56028000

34183460 <HAL_RCC_GetSysClockFreq>:
34183460:	4a22      	ldr	r2, [pc, #136]	@ (341834ec <HAL_RCC_GetSysClockFreq+0x8c>)
34183462:	f8d2 10c8 	ldr.w	r1, [r2, #200]	@ 0xc8
34183466:	f8d2 00c8 	ldr.w	r0, [r2, #200]	@ 0xc8
3418346a:	6a13      	ldr	r3, [r2, #32]
3418346c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34183470:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34183474:	d01a      	beq.n	341834ac <HAL_RCC_GetSysClockFreq+0x4c>
34183476:	d805      	bhi.n	34183484 <HAL_RCC_GetSysClockFreq+0x24>
34183478:	b1d3      	cbz	r3, 341834b0 <HAL_RCC_GetSysClockFreq+0x50>
3418347a:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418347c:	059b      	lsls	r3, r3, #22
3418347e:	d51f      	bpl.n	341834c0 <HAL_RCC_GetSysClockFreq+0x60>
34183480:	481b      	ldr	r0, [pc, #108]	@ (341834f0 <HAL_RCC_GetSysClockFreq+0x90>)
34183482:	4770      	bx	lr
34183484:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34183488:	d118      	bne.n	341834bc <HAL_RCC_GetSysClockFreq+0x5c>
3418348a:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
3418348e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34183492:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34183496:	b510      	push	{r4, lr}
34183498:	f100 0401 	add.w	r4, r0, #1
3418349c:	d01a      	beq.n	341834d4 <HAL_RCC_GetSysClockFreq+0x74>
3418349e:	d811      	bhi.n	341834c4 <HAL_RCC_GetSysClockFreq+0x64>
341834a0:	b1f9      	cbz	r1, 341834e2 <HAL_RCC_GetSysClockFreq+0x82>
341834a2:	f002 f91b 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
341834a6:	fbb0 f0f4 	udiv	r0, r0, r4
341834aa:	bd10      	pop	{r4, pc}
341834ac:	4811      	ldr	r0, [pc, #68]	@ (341834f4 <HAL_RCC_GetSysClockFreq+0x94>)
341834ae:	4770      	bx	lr
341834b0:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341834b2:	4811      	ldr	r0, [pc, #68]	@ (341834f8 <HAL_RCC_GetSysClockFreq+0x98>)
341834b4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341834b8:	40d8      	lsrs	r0, r3
341834ba:	4770      	bx	lr
341834bc:	2000      	movs	r0, #0
341834be:	4770      	bx	lr
341834c0:	480e      	ldr	r0, [pc, #56]	@ (341834fc <HAL_RCC_GetSysClockFreq+0x9c>)
341834c2:	4770      	bx	lr
341834c4:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341834c8:	d109      	bne.n	341834de <HAL_RCC_GetSysClockFreq+0x7e>
341834ca:	f002 fa7b 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
341834ce:	fbb0 f0f4 	udiv	r0, r0, r4
341834d2:	bd10      	pop	{r4, pc}
341834d4:	f002 f9bc 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
341834d8:	fbb0 f0f4 	udiv	r0, r0, r4
341834dc:	bd10      	pop	{r4, pc}
341834de:	2000      	movs	r0, #0
341834e0:	bd10      	pop	{r4, pc}
341834e2:	f002 f841 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
341834e6:	fbb0 f0f4 	udiv	r0, r0, r4
341834ea:	bd10      	pop	{r4, pc}
341834ec:	56028000 	.word	0x56028000
341834f0:	00f42400 	.word	0x00f42400
341834f4:	02dc6c00 	.word	0x02dc6c00
341834f8:	03d09000 	.word	0x03d09000
341834fc:	003d0900 	.word	0x003d0900

34183500 <HAL_RCC_GetClockConfig>:
34183500:	227f      	movs	r2, #127	@ 0x7f
34183502:	4b25      	ldr	r3, [pc, #148]	@ (34183598 <HAL_RCC_GetClockConfig+0x98>)
34183504:	b410      	push	{r4}
34183506:	6002      	str	r2, [r0, #0]
34183508:	6a1a      	ldr	r2, [r3, #32]
3418350a:	ed9f 4b1f 	vldr	d4, [pc, #124]	@ 34183588 <HAL_RCC_GetClockConfig+0x88>
3418350e:	ed9f 5b20 	vldr	d5, [pc, #128]	@ 34183590 <HAL_RCC_GetClockConfig+0x90>
34183512:	0912      	lsrs	r2, r2, #4
34183514:	f402 3440 	and.w	r4, r2, #196608	@ 0x30000
34183518:	f002 7240 	and.w	r2, r2, #50331648	@ 0x3000000
3418351c:	e9c0 4201 	strd	r4, r2, [r0, #4]
34183520:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34183522:	f85d 4b04 	ldr.w	r4, [sp], #4
34183526:	eea6 2b10 	vdup.32	q3, r2
3418352a:	ef06 6154 	vand	q3, q3, q2
3418352e:	ed80 7f03 	vstrw.32	q3, [r0, #12]
34183532:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
34183536:	61c2      	str	r2, [r0, #28]
34183538:	f8d3 20c4 	ldr.w	r2, [r3, #196]	@ 0xc4
3418353c:	f3c2 4107 	ubfx	r1, r2, #16, #8
34183540:	3101      	adds	r1, #1
34183542:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34183546:	e9c0 2108 	strd	r2, r1, [r0, #32]
3418354a:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
3418354e:	f3c2 4107 	ubfx	r1, r2, #16, #8
34183552:	3101      	adds	r1, #1
34183554:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34183558:	e9c0 210a 	strd	r2, r1, [r0, #40]	@ 0x28
3418355c:	f8d3 20d8 	ldr.w	r2, [r3, #216]	@ 0xd8
34183560:	f3c2 4107 	ubfx	r1, r2, #16, #8
34183564:	3101      	adds	r1, #1
34183566:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
3418356a:	e9c0 210c 	strd	r2, r1, [r0, #48]	@ 0x30
3418356e:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34183572:	f3c3 4207 	ubfx	r2, r3, #16, #8
34183576:	3201      	adds	r2, #1
34183578:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418357c:	e9c0 320e 	strd	r3, r2, [r0, #56]	@ 0x38
34183580:	4770      	bx	lr
34183582:	bf00      	nop
34183584:	f3af 8000 	nop.w
34183588:	00700000 	.word	0x00700000
3418358c:	00000007 	.word	0x00000007
34183590:	00000070 	.word	0x00000070
34183594:	00007000 	.word	0x00007000
34183598:	56028000 	.word	0x56028000

3418359c <HAL_RCCEx_PeriphCLKConfig>:
3418359c:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
341835a0:	e9d0 3200 	ldrd	r3, r2, [r0]
341835a4:	011e      	lsls	r6, r3, #4
341835a6:	4604      	mov	r4, r0
341835a8:	f003 6800 	and.w	r8, r3, #134217728	@ 0x8000000
341835ac:	d51c      	bpl.n	341835e8 <HAL_RCCEx_PeriphCLKConfig+0x4c>
341835ae:	4915      	ldr	r1, [pc, #84]	@ (34183604 <HAL_RCCEx_PeriphCLKConfig+0x68>)
341835b0:	f8d0 0188 	ldr.w	r0, [r0, #392]	@ 0x188
341835b4:	f8d1 115c 	ldr.w	r1, [r1, #348]	@ 0x15c
341835b8:	f411 7140 	ands.w	r1, r1, #768	@ 0x300
341835bc:	f040 879d 	bne.w	341844fa <HAL_RCCEx_PeriphCLKConfig+0xf5e>
341835c0:	f5b0 7f80 	cmp.w	r0, #256	@ 0x100
341835c4:	f001 87b3 	beq.w	3418552e <HAL_RCCEx_PeriphCLKConfig+0x1f92>
341835c8:	f400 7640 	and.w	r6, r0, #768	@ 0x300
341835cc:	f5b6 7f40 	cmp.w	r6, #768	@ 0x300
341835d0:	f001 80cc 	beq.w	3418476c <HAL_RCCEx_PeriphCLKConfig+0x11d0>
341835d4:	f04f 0800 	mov.w	r8, #0
341835d8:	4d0a      	ldr	r5, [pc, #40]	@ (34183604 <HAL_RCCEx_PeriphCLKConfig+0x68>)
341835da:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
341835de:	f421 7140 	bic.w	r1, r1, #768	@ 0x300
341835e2:	4331      	orrs	r1, r6
341835e4:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
341835e8:	0759      	lsls	r1, r3, #29
341835ea:	d528      	bpl.n	3418363e <HAL_RCCEx_PeriphCLKConfig+0xa2>
341835ec:	f8d4 60b8 	ldr.w	r6, [r4, #184]	@ 0xb8
341835f0:	1ef1      	subs	r1, r6, #3
341835f2:	2904      	cmp	r1, #4
341835f4:	d81b      	bhi.n	3418362e <HAL_RCCEx_PeriphCLKConfig+0x92>
341835f6:	e8df f011 	tbh	[pc, r1, lsl #1]
341835fa:	07d3      	.short	0x07d3
341835fc:	07920007 	.word	0x07920007
34183600:	07bc07a7 	.word	0x07bc07a7
34183604:	56028000 	.word	0x56028000
34183608:	f04f 0c10 	mov.w	ip, #16
3418360c:	4dbe      	ldr	r5, [pc, #760]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
3418360e:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34183610:	f8d5 10d4 	ldr.w	r1, [r5, #212]	@ 0xd4
34183614:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34183616:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418361a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418361e:	3f01      	subs	r7, #1
34183620:	4301      	orrs	r1, r0
34183622:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183626:	f8c5 10d4 	str.w	r1, [r5, #212]	@ 0xd4
3418362a:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
3418362e:	4db6      	ldr	r5, [pc, #728]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183630:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34183634:	f021 0107 	bic.w	r1, r1, #7
34183638:	4331      	orrs	r1, r6
3418363a:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
3418363e:	0257      	lsls	r7, r2, #9
34183640:	d51e      	bpl.n	34183680 <HAL_RCCEx_PeriphCLKConfig+0xe4>
34183642:	f8d4 10ac 	ldr.w	r1, [r4, #172]	@ 0xac
34183646:	4db1      	ldr	r5, [pc, #708]	@ (3418390c <HAL_RCCEx_PeriphCLKConfig+0x370>)
34183648:	42a9      	cmp	r1, r5
3418364a:	f001 813f 	beq.w	341848cc <HAL_RCCEx_PeriphCLKConfig+0x1330>
3418364e:	4db0      	ldr	r5, [pc, #704]	@ (34183910 <HAL_RCCEx_PeriphCLKConfig+0x374>)
34183650:	42a9      	cmp	r1, r5
34183652:	f001 8684 	beq.w	3418535e <HAL_RCCEx_PeriphCLKConfig+0x1dc2>
34183656:	4daf      	ldr	r5, [pc, #700]	@ (34183914 <HAL_RCCEx_PeriphCLKConfig+0x378>)
34183658:	42a9      	cmp	r1, r5
3418365a:	f000 87e8 	beq.w	3418462e <HAL_RCCEx_PeriphCLKConfig+0x1092>
3418365e:	4eae      	ldr	r6, [pc, #696]	@ (34183918 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34183660:	b2cf      	uxtb	r7, r1
34183662:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183666:	59bd      	ldr	r5, [r7, r6]
34183668:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418366c:	fa0c fc0e 	lsl.w	ip, ip, lr
34183670:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183674:	ea25 050c 	bic.w	r5, r5, ip
34183678:	fa01 f10e 	lsl.w	r1, r1, lr
3418367c:	4329      	orrs	r1, r5
3418367e:	51b9      	str	r1, [r7, r6]
34183680:	0216      	lsls	r6, r2, #8
34183682:	d51e      	bpl.n	341836c2 <HAL_RCCEx_PeriphCLKConfig+0x126>
34183684:	f8d4 10b0 	ldr.w	r1, [r4, #176]	@ 0xb0
34183688:	4da4      	ldr	r5, [pc, #656]	@ (3418391c <HAL_RCCEx_PeriphCLKConfig+0x380>)
3418368a:	42a9      	cmp	r1, r5
3418368c:	f001 8133 	beq.w	341848f6 <HAL_RCCEx_PeriphCLKConfig+0x135a>
34183690:	4da3      	ldr	r5, [pc, #652]	@ (34183920 <HAL_RCCEx_PeriphCLKConfig+0x384>)
34183692:	42a9      	cmp	r1, r5
34183694:	f001 8678 	beq.w	34185388 <HAL_RCCEx_PeriphCLKConfig+0x1dec>
34183698:	4da2      	ldr	r5, [pc, #648]	@ (34183924 <HAL_RCCEx_PeriphCLKConfig+0x388>)
3418369a:	42a9      	cmp	r1, r5
3418369c:	f000 87cd 	beq.w	3418463a <HAL_RCCEx_PeriphCLKConfig+0x109e>
341836a0:	4e9d      	ldr	r6, [pc, #628]	@ (34183918 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
341836a2:	b2cf      	uxtb	r7, r1
341836a4:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341836a8:	59bd      	ldr	r5, [r7, r6]
341836aa:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341836ae:	fa0c fc0e 	lsl.w	ip, ip, lr
341836b2:	f3c1 4107 	ubfx	r1, r1, #16, #8
341836b6:	ea25 050c 	bic.w	r5, r5, ip
341836ba:	fa01 f10e 	lsl.w	r1, r1, lr
341836be:	4329      	orrs	r1, r5
341836c0:	51b9      	str	r1, [r7, r6]
341836c2:	01d5      	lsls	r5, r2, #7
341836c4:	d51e      	bpl.n	34183704 <HAL_RCCEx_PeriphCLKConfig+0x168>
341836c6:	f8d4 10b4 	ldr.w	r1, [r4, #180]	@ 0xb4
341836ca:	4d97      	ldr	r5, [pc, #604]	@ (34183928 <HAL_RCCEx_PeriphCLKConfig+0x38c>)
341836cc:	42a9      	cmp	r1, r5
341836ce:	f001 8165 	beq.w	3418499c <HAL_RCCEx_PeriphCLKConfig+0x1400>
341836d2:	4d96      	ldr	r5, [pc, #600]	@ (3418392c <HAL_RCCEx_PeriphCLKConfig+0x390>)
341836d4:	42a9      	cmp	r1, r5
341836d6:	f001 862d 	beq.w	34185334 <HAL_RCCEx_PeriphCLKConfig+0x1d98>
341836da:	4d95      	ldr	r5, [pc, #596]	@ (34183930 <HAL_RCCEx_PeriphCLKConfig+0x394>)
341836dc:	42a9      	cmp	r1, r5
341836de:	f000 8794 	beq.w	3418460a <HAL_RCCEx_PeriphCLKConfig+0x106e>
341836e2:	4e8d      	ldr	r6, [pc, #564]	@ (34183918 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
341836e4:	b2cf      	uxtb	r7, r1
341836e6:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341836ea:	59bd      	ldr	r5, [r7, r6]
341836ec:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341836f0:	fa0c fc0e 	lsl.w	ip, ip, lr
341836f4:	f3c1 4107 	ubfx	r1, r1, #16, #8
341836f8:	ea25 050c 	bic.w	r5, r5, ip
341836fc:	fa01 f10e 	lsl.w	r1, r1, lr
34183700:	4329      	orrs	r1, r5
34183702:	51b9      	str	r1, [r7, r6]
34183704:	0518      	lsls	r0, r3, #20
34183706:	d512      	bpl.n	3418372e <HAL_RCCEx_PeriphCLKConfig+0x192>
34183708:	f8d4 50a8 	ldr.w	r5, [r4, #168]	@ 0xa8
3418370c:	2d20      	cmp	r5, #32
3418370e:	f001 825b 	beq.w	34184bc8 <HAL_RCCEx_PeriphCLKConfig+0x162c>
34183712:	2d30      	cmp	r5, #48	@ 0x30
34183714:	f001 84a6 	beq.w	34185064 <HAL_RCCEx_PeriphCLKConfig+0x1ac8>
34183718:	2d10      	cmp	r5, #16
3418371a:	f000 87a0 	beq.w	3418465e <HAL_RCCEx_PeriphCLKConfig+0x10c2>
3418371e:	4e7a      	ldr	r6, [pc, #488]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183720:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
34183724:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
34183728:	4329      	orrs	r1, r5
3418372a:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
3418372e:	0059      	lsls	r1, r3, #1
34183730:	d51e      	bpl.n	34183770 <HAL_RCCEx_PeriphCLKConfig+0x1d4>
34183732:	f8d4 112c 	ldr.w	r1, [r4, #300]	@ 0x12c
34183736:	4d7f      	ldr	r5, [pc, #508]	@ (34183934 <HAL_RCCEx_PeriphCLKConfig+0x398>)
34183738:	42a9      	cmp	r1, r5
3418373a:	f001 811a 	beq.w	34184972 <HAL_RCCEx_PeriphCLKConfig+0x13d6>
3418373e:	4d7e      	ldr	r5, [pc, #504]	@ (34183938 <HAL_RCCEx_PeriphCLKConfig+0x39c>)
34183740:	42a9      	cmp	r1, r5
34183742:	f001 85e2 	beq.w	3418530a <HAL_RCCEx_PeriphCLKConfig+0x1d6e>
34183746:	4d7d      	ldr	r5, [pc, #500]	@ (3418393c <HAL_RCCEx_PeriphCLKConfig+0x3a0>)
34183748:	42a9      	cmp	r1, r5
3418374a:	f000 8758 	beq.w	341845fe <HAL_RCCEx_PeriphCLKConfig+0x1062>
3418374e:	4e72      	ldr	r6, [pc, #456]	@ (34183918 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34183750:	b2cf      	uxtb	r7, r1
34183752:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183756:	59bd      	ldr	r5, [r7, r6]
34183758:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418375c:	fa0c fc0e 	lsl.w	ip, ip, lr
34183760:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183764:	ea25 050c 	bic.w	r5, r5, ip
34183768:	fa01 f10e 	lsl.w	r1, r1, lr
3418376c:	4329      	orrs	r1, r5
3418376e:	51b9      	str	r1, [r7, r6]
34183770:	2b00      	cmp	r3, #0
34183772:	da1e      	bge.n	341837b2 <HAL_RCCEx_PeriphCLKConfig+0x216>
34183774:	f8d4 1130 	ldr.w	r1, [r4, #304]	@ 0x130
34183778:	4d71      	ldr	r5, [pc, #452]	@ (34183940 <HAL_RCCEx_PeriphCLKConfig+0x3a4>)
3418377a:	42a9      	cmp	r1, r5
3418377c:	f001 807c 	beq.w	34184878 <HAL_RCCEx_PeriphCLKConfig+0x12dc>
34183780:	4d70      	ldr	r5, [pc, #448]	@ (34183944 <HAL_RCCEx_PeriphCLKConfig+0x3a8>)
34183782:	42a9      	cmp	r1, r5
34183784:	f001 867d 	beq.w	34185482 <HAL_RCCEx_PeriphCLKConfig+0x1ee6>
34183788:	4d6f      	ldr	r5, [pc, #444]	@ (34183948 <HAL_RCCEx_PeriphCLKConfig+0x3ac>)
3418378a:	42a9      	cmp	r1, r5
3418378c:	f000 875b 	beq.w	34184646 <HAL_RCCEx_PeriphCLKConfig+0x10aa>
34183790:	4e61      	ldr	r6, [pc, #388]	@ (34183918 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34183792:	b2cf      	uxtb	r7, r1
34183794:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183798:	59bd      	ldr	r5, [r7, r6]
3418379a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418379e:	fa0c fc0e 	lsl.w	ip, ip, lr
341837a2:	f3c1 4107 	ubfx	r1, r1, #16, #8
341837a6:	ea25 050c 	bic.w	r5, r5, ip
341837aa:	fa01 f10e 	lsl.w	r1, r1, lr
341837ae:	4329      	orrs	r1, r5
341837b0:	51b9      	str	r1, [r7, r6]
341837b2:	07df      	lsls	r7, r3, #31
341837b4:	d51a      	bpl.n	341837ec <HAL_RCCEx_PeriphCLKConfig+0x250>
341837b6:	f8d4 50bc 	ldr.w	r5, [r4, #188]	@ 0xbc
341837ba:	2d20      	cmp	r5, #32
341837bc:	f001 8230 	beq.w	34184c20 <HAL_RCCEx_PeriphCLKConfig+0x1684>
341837c0:	2d30      	cmp	r5, #48	@ 0x30
341837c2:	f001 84a3 	beq.w	3418510c <HAL_RCCEx_PeriphCLKConfig+0x1b70>
341837c6:	2d10      	cmp	r5, #16
341837c8:	f000 8725 	beq.w	34184616 <HAL_RCCEx_PeriphCLKConfig+0x107a>
341837cc:	f8d4 10c0 	ldr.w	r1, [r4, #192]	@ 0xc0
341837d0:	4e4d      	ldr	r6, [pc, #308]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341837d2:	f101 3cff 	add.w	ip, r1, #4294967295	@ 0xffffffff
341837d6:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
341837da:	f421 417f 	bic.w	r1, r1, #65280	@ 0xff00
341837de:	f021 0170 	bic.w	r1, r1, #112	@ 0x70
341837e2:	4329      	orrs	r1, r5
341837e4:	ea41 210c 	orr.w	r1, r1, ip, lsl #8
341837e8:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
341837ec:	079e      	lsls	r6, r3, #30
341837ee:	d512      	bpl.n	34183816 <HAL_RCCEx_PeriphCLKConfig+0x27a>
341837f0:	f8d4 50c4 	ldr.w	r5, [r4, #196]	@ 0xc4
341837f4:	2d02      	cmp	r5, #2
341837f6:	f001 81bd 	beq.w	34184b74 <HAL_RCCEx_PeriphCLKConfig+0x15d8>
341837fa:	2d03      	cmp	r5, #3
341837fc:	f001 8447 	beq.w	3418508e <HAL_RCCEx_PeriphCLKConfig+0x1af2>
34183800:	2d01      	cmp	r5, #1
34183802:	f000 8732 	beq.w	3418466a <HAL_RCCEx_PeriphCLKConfig+0x10ce>
34183806:	4e40      	ldr	r6, [pc, #256]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183808:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
3418380c:	f021 0107 	bic.w	r1, r1, #7
34183810:	4329      	orrs	r1, r5
34183812:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34183816:	071d      	lsls	r5, r3, #28
34183818:	d515      	bpl.n	34183846 <HAL_RCCEx_PeriphCLKConfig+0x2aa>
3418381a:	f44f 3700 	mov.w	r7, #131072	@ 0x20000
3418381e:	4d3a      	ldr	r5, [pc, #232]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183820:	f8d4 6094 	ldr.w	r6, [r4, #148]	@ 0x94
34183824:	f8d5 1108 	ldr.w	r1, [r5, #264]	@ 0x108
34183828:	f106 3cff 	add.w	ip, r6, #4294967295	@ 0xffffffff
3418382c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183830:	f8d4 6090 	ldr.w	r6, [r4, #144]	@ 0x90
34183834:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183838:	4331      	orrs	r1, r6
3418383a:	ea41 410c 	orr.w	r1, r1, ip, lsl #16
3418383e:	f8c5 1108 	str.w	r1, [r5, #264]	@ 0x108
34183842:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183846:	06d8      	lsls	r0, r3, #27
34183848:	d514      	bpl.n	34183874 <HAL_RCCEx_PeriphCLKConfig+0x2d8>
3418384a:	f8d4 50c8 	ldr.w	r5, [r4, #200]	@ 0xc8
3418384e:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
34183852:	f001 80cd 	beq.w	341849f0 <HAL_RCCEx_PeriphCLKConfig+0x1454>
34183856:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
3418385a:	d103      	bne.n	34183864 <HAL_RCCEx_PeriphCLKConfig+0x2c8>
3418385c:	2640      	movs	r6, #64	@ 0x40
3418385e:	492a      	ldr	r1, [pc, #168]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183860:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183864:	4e28      	ldr	r6, [pc, #160]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183866:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
3418386a:	f421 1140 	bic.w	r1, r1, #3145728	@ 0x300000
3418386e:	4329      	orrs	r1, r5
34183870:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34183874:	0699      	lsls	r1, r3, #26
34183876:	d514      	bpl.n	341838a2 <HAL_RCCEx_PeriphCLKConfig+0x306>
34183878:	f8d4 50cc 	ldr.w	r5, [r4, #204]	@ 0xcc
3418387c:	f5b5 5f00 	cmp.w	r5, #8192	@ 0x2000
34183880:	f001 80a1 	beq.w	341849c6 <HAL_RCCEx_PeriphCLKConfig+0x142a>
34183884:	f5b5 5f80 	cmp.w	r5, #4096	@ 0x1000
34183888:	d103      	bne.n	34183892 <HAL_RCCEx_PeriphCLKConfig+0x2f6>
3418388a:	2640      	movs	r6, #64	@ 0x40
3418388c:	491e      	ldr	r1, [pc, #120]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
3418388e:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183892:	4e1d      	ldr	r6, [pc, #116]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183894:	f8d6 1148 	ldr.w	r1, [r6, #328]	@ 0x148
34183898:	f421 5140 	bic.w	r1, r1, #12288	@ 0x3000
3418389c:	4329      	orrs	r1, r5
3418389e:	f8c6 1148 	str.w	r1, [r6, #328]	@ 0x148
341838a2:	065f      	lsls	r7, r3, #25
341838a4:	d509      	bpl.n	341838ba <HAL_RCCEx_PeriphCLKConfig+0x31e>
341838a6:	4d18      	ldr	r5, [pc, #96]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341838a8:	f8d4 60d0 	ldr.w	r6, [r4, #208]	@ 0xd0
341838ac:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
341838b0:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
341838b4:	4331      	orrs	r1, r6
341838b6:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
341838ba:	061e      	lsls	r6, r3, #24
341838bc:	d509      	bpl.n	341838d2 <HAL_RCCEx_PeriphCLKConfig+0x336>
341838be:	4d12      	ldr	r5, [pc, #72]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341838c0:	f8d4 60d4 	ldr.w	r6, [r4, #212]	@ 0xd4
341838c4:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
341838c8:	f421 1180 	bic.w	r1, r1, #1048576	@ 0x100000
341838cc:	4331      	orrs	r1, r6
341838ce:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
341838d2:	05dd      	lsls	r5, r3, #23
341838d4:	d509      	bpl.n	341838ea <HAL_RCCEx_PeriphCLKConfig+0x34e>
341838d6:	4d0c      	ldr	r5, [pc, #48]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341838d8:	f8d4 60d8 	ldr.w	r6, [r4, #216]	@ 0xd8
341838dc:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
341838e0:	f021 7180 	bic.w	r1, r1, #16777216	@ 0x1000000
341838e4:	4331      	orrs	r1, r6
341838e6:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
341838ea:	0598      	lsls	r0, r3, #22
341838ec:	d53b      	bpl.n	34183966 <HAL_RCCEx_PeriphCLKConfig+0x3ca>
341838ee:	f8d4 60dc 	ldr.w	r6, [r4, #220]	@ 0xdc
341838f2:	2e02      	cmp	r6, #2
341838f4:	f001 8093 	beq.w	34184a1e <HAL_RCCEx_PeriphCLKConfig+0x1482>
341838f8:	2e01      	cmp	r6, #1
341838fa:	d127      	bne.n	3418394c <HAL_RCCEx_PeriphCLKConfig+0x3b0>
341838fc:	2540      	movs	r5, #64	@ 0x40
341838fe:	4902      	ldr	r1, [pc, #8]	@ (34183908 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183900:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183904:	e022      	b.n	3418394c <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34183906:	bf00      	nop
34183908:	56028000 	.word	0x56028000
3418390c:	03020014 	.word	0x03020014
34183910:	03030014 	.word	0x03030014
34183914:	03010014 	.word	0x03010014
34183918:	56028144 	.word	0x56028144
3418391c:	03020414 	.word	0x03020414
34183920:	03030414 	.word	0x03030414
34183924:	03010414 	.word	0x03010414
34183928:	03020814 	.word	0x03020814
3418392c:	03030814 	.word	0x03030814
34183930:	03010814 	.word	0x03010814
34183934:	0302001c 	.word	0x0302001c
34183938:	0303001c 	.word	0x0303001c
3418393c:	0301001c 	.word	0x0301001c
34183940:	0302041c 	.word	0x0302041c
34183944:	0303041c 	.word	0x0303041c
34183948:	0301041c 	.word	0x0301041c
3418394c:	f8d4 10e0 	ldr.w	r1, [r4, #224]	@ 0xe0
34183950:	4fb6      	ldr	r7, [pc, #728]	@ (34183c2c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183952:	1e4d      	subs	r5, r1, #1
34183954:	f8d7 1148 	ldr.w	r1, [r7, #328]	@ 0x148
34183958:	f021 01f3 	bic.w	r1, r1, #243	@ 0xf3
3418395c:	4331      	orrs	r1, r6
3418395e:	ea41 1105 	orr.w	r1, r1, r5, lsl #4
34183962:	f8c7 1148 	str.w	r1, [r7, #328]	@ 0x148
34183966:	0559      	lsls	r1, r3, #21
34183968:	d512      	bpl.n	34183990 <HAL_RCCEx_PeriphCLKConfig+0x3f4>
3418396a:	f8d4 50e4 	ldr.w	r5, [r4, #228]	@ 0xe4
3418396e:	2d02      	cmp	r5, #2
34183970:	f001 813f 	beq.w	34184bf2 <HAL_RCCEx_PeriphCLKConfig+0x1656>
34183974:	2d01      	cmp	r5, #1
34183976:	d103      	bne.n	34183980 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34183978:	2640      	movs	r6, #64	@ 0x40
3418397a:	49ac      	ldr	r1, [pc, #688]	@ (34183c2c <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418397c:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183980:	4eaa      	ldr	r6, [pc, #680]	@ (34183c2c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183982:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
34183986:	f021 0103 	bic.w	r1, r1, #3
3418398a:	4329      	orrs	r1, r5
3418398c:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34183990:	04df      	lsls	r7, r3, #19
34183992:	d51e      	bpl.n	341839d2 <HAL_RCCEx_PeriphCLKConfig+0x436>
34183994:	f8d4 10e8 	ldr.w	r1, [r4, #232]	@ 0xe8
34183998:	4da5      	ldr	r5, [pc, #660]	@ (34183c30 <HAL_RCCEx_PeriphCLKConfig+0x694>)
3418399a:	42a9      	cmp	r1, r5
3418399c:	f001 806b 	beq.w	34184a76 <HAL_RCCEx_PeriphCLKConfig+0x14da>
341839a0:	4da4      	ldr	r5, [pc, #656]	@ (34183c34 <HAL_RCCEx_PeriphCLKConfig+0x698>)
341839a2:	42a9      	cmp	r1, r5
341839a4:	f001 8487 	beq.w	341852b6 <HAL_RCCEx_PeriphCLKConfig+0x1d1a>
341839a8:	4da3      	ldr	r5, [pc, #652]	@ (34183c38 <HAL_RCCEx_PeriphCLKConfig+0x69c>)
341839aa:	42a9      	cmp	r1, r5
341839ac:	f000 860f 	beq.w	341845ce <HAL_RCCEx_PeriphCLKConfig+0x1032>
341839b0:	4ea2      	ldr	r6, [pc, #648]	@ (34183c3c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341839b2:	b2cf      	uxtb	r7, r1
341839b4:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341839b8:	59bd      	ldr	r5, [r7, r6]
341839ba:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341839be:	fa0c fc0e 	lsl.w	ip, ip, lr
341839c2:	f3c1 4107 	ubfx	r1, r1, #16, #8
341839c6:	ea25 050c 	bic.w	r5, r5, ip
341839ca:	fa01 f10e 	lsl.w	r1, r1, lr
341839ce:	4329      	orrs	r1, r5
341839d0:	51b9      	str	r1, [r7, r6]
341839d2:	049e      	lsls	r6, r3, #18
341839d4:	d51e      	bpl.n	34183a14 <HAL_RCCEx_PeriphCLKConfig+0x478>
341839d6:	f8d4 10ec 	ldr.w	r1, [r4, #236]	@ 0xec
341839da:	4d99      	ldr	r5, [pc, #612]	@ (34183c40 <HAL_RCCEx_PeriphCLKConfig+0x6a4>)
341839dc:	42a9      	cmp	r1, r5
341839de:	f001 8134 	beq.w	34184c4a <HAL_RCCEx_PeriphCLKConfig+0x16ae>
341839e2:	4d98      	ldr	r5, [pc, #608]	@ (34183c44 <HAL_RCCEx_PeriphCLKConfig+0x6a8>)
341839e4:	42a9      	cmp	r1, r5
341839e6:	f001 83a9 	beq.w	3418513c <HAL_RCCEx_PeriphCLKConfig+0x1ba0>
341839ea:	4d97      	ldr	r5, [pc, #604]	@ (34183c48 <HAL_RCCEx_PeriphCLKConfig+0x6ac>)
341839ec:	42a9      	cmp	r1, r5
341839ee:	f000 8600 	beq.w	341845f2 <HAL_RCCEx_PeriphCLKConfig+0x1056>
341839f2:	4e92      	ldr	r6, [pc, #584]	@ (34183c3c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341839f4:	b2cf      	uxtb	r7, r1
341839f6:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341839fa:	59bd      	ldr	r5, [r7, r6]
341839fc:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183a00:	fa0c fc0e 	lsl.w	ip, ip, lr
34183a04:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183a08:	ea25 050c 	bic.w	r5, r5, ip
34183a0c:	fa01 f10e 	lsl.w	r1, r1, lr
34183a10:	4329      	orrs	r1, r5
34183a12:	51b9      	str	r1, [r7, r6]
34183a14:	045d      	lsls	r5, r3, #17
34183a16:	d51e      	bpl.n	34183a56 <HAL_RCCEx_PeriphCLKConfig+0x4ba>
34183a18:	f8d4 10f0 	ldr.w	r1, [r4, #240]	@ 0xf0
34183a1c:	4d8b      	ldr	r5, [pc, #556]	@ (34183c4c <HAL_RCCEx_PeriphCLKConfig+0x6b0>)
34183a1e:	42a9      	cmp	r1, r5
34183a20:	f001 803e 	beq.w	34184aa0 <HAL_RCCEx_PeriphCLKConfig+0x1504>
34183a24:	4d8a      	ldr	r5, [pc, #552]	@ (34183c50 <HAL_RCCEx_PeriphCLKConfig+0x6b4>)
34183a26:	42a9      	cmp	r1, r5
34183a28:	f001 845a 	beq.w	341852e0 <HAL_RCCEx_PeriphCLKConfig+0x1d44>
34183a2c:	4d89      	ldr	r5, [pc, #548]	@ (34183c54 <HAL_RCCEx_PeriphCLKConfig+0x6b8>)
34183a2e:	42a9      	cmp	r1, r5
34183a30:	f000 85d9 	beq.w	341845e6 <HAL_RCCEx_PeriphCLKConfig+0x104a>
34183a34:	4e81      	ldr	r6, [pc, #516]	@ (34183c3c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183a36:	b2cf      	uxtb	r7, r1
34183a38:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183a3c:	59bd      	ldr	r5, [r7, r6]
34183a3e:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183a42:	fa0c fc0e 	lsl.w	ip, ip, lr
34183a46:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183a4a:	ea25 050c 	bic.w	r5, r5, ip
34183a4e:	fa01 f10e 	lsl.w	r1, r1, lr
34183a52:	4329      	orrs	r1, r5
34183a54:	51b9      	str	r1, [r7, r6]
34183a56:	0418      	lsls	r0, r3, #16
34183a58:	d51e      	bpl.n	34183a98 <HAL_RCCEx_PeriphCLKConfig+0x4fc>
34183a5a:	f8d4 10f4 	ldr.w	r1, [r4, #244]	@ 0xf4
34183a5e:	4d7e      	ldr	r5, [pc, #504]	@ (34183c58 <HAL_RCCEx_PeriphCLKConfig+0x6bc>)
34183a60:	42a9      	cmp	r1, r5
34183a62:	f001 8072 	beq.w	34184b4a <HAL_RCCEx_PeriphCLKConfig+0x15ae>
34183a66:	4d7d      	ldr	r5, [pc, #500]	@ (34183c5c <HAL_RCCEx_PeriphCLKConfig+0x6c0>)
34183a68:	42a9      	cmp	r1, r5
34183a6a:	f001 82e6 	beq.w	3418503a <HAL_RCCEx_PeriphCLKConfig+0x1a9e>
34183a6e:	4d7c      	ldr	r5, [pc, #496]	@ (34183c60 <HAL_RCCEx_PeriphCLKConfig+0x6c4>)
34183a70:	42a9      	cmp	r1, r5
34183a72:	f000 85ee 	beq.w	34184652 <HAL_RCCEx_PeriphCLKConfig+0x10b6>
34183a76:	4e71      	ldr	r6, [pc, #452]	@ (34183c3c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183a78:	b2cf      	uxtb	r7, r1
34183a7a:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183a7e:	59bd      	ldr	r5, [r7, r6]
34183a80:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183a84:	fa0c fc0e 	lsl.w	ip, ip, lr
34183a88:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183a8c:	ea25 050c 	bic.w	r5, r5, ip
34183a90:	fa01 f10e 	lsl.w	r1, r1, lr
34183a94:	4329      	orrs	r1, r5
34183a96:	51b9      	str	r1, [r7, r6]
34183a98:	03d9      	lsls	r1, r3, #15
34183a9a:	d51e      	bpl.n	34183ada <HAL_RCCEx_PeriphCLKConfig+0x53e>
34183a9c:	f8d4 10f8 	ldr.w	r1, [r4, #248]	@ 0xf8
34183aa0:	4d70      	ldr	r5, [pc, #448]	@ (34183c64 <HAL_RCCEx_PeriphCLKConfig+0x6c8>)
34183aa2:	42a9      	cmp	r1, r5
34183aa4:	f000 8750 	beq.w	34184948 <HAL_RCCEx_PeriphCLKConfig+0x13ac>
34183aa8:	4d6f      	ldr	r5, [pc, #444]	@ (34183c68 <HAL_RCCEx_PeriphCLKConfig+0x6cc>)
34183aaa:	42a9      	cmp	r1, r5
34183aac:	f001 8481 	beq.w	341853b2 <HAL_RCCEx_PeriphCLKConfig+0x1e16>
34183ab0:	4d6e      	ldr	r5, [pc, #440]	@ (34183c6c <HAL_RCCEx_PeriphCLKConfig+0x6d0>)
34183ab2:	42a9      	cmp	r1, r5
34183ab4:	f000 8591 	beq.w	341845da <HAL_RCCEx_PeriphCLKConfig+0x103e>
34183ab8:	4e60      	ldr	r6, [pc, #384]	@ (34183c3c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183aba:	b2cf      	uxtb	r7, r1
34183abc:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183ac0:	59bd      	ldr	r5, [r7, r6]
34183ac2:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183ac6:	fa0c fc0e 	lsl.w	ip, ip, lr
34183aca:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183ace:	ea25 050c 	bic.w	r5, r5, ip
34183ad2:	fa01 f10e 	lsl.w	r1, r1, lr
34183ad6:	4329      	orrs	r1, r5
34183ad8:	51b9      	str	r1, [r7, r6]
34183ada:	039f      	lsls	r7, r3, #14
34183adc:	d51e      	bpl.n	34183b1c <HAL_RCCEx_PeriphCLKConfig+0x580>
34183ade:	f8d4 10fc 	ldr.w	r1, [r4, #252]	@ 0xfc
34183ae2:	4d63      	ldr	r5, [pc, #396]	@ (34183c70 <HAL_RCCEx_PeriphCLKConfig+0x6d4>)
34183ae4:	42a9      	cmp	r1, r5
34183ae6:	f000 86dc 	beq.w	341848a2 <HAL_RCCEx_PeriphCLKConfig+0x1306>
34183aea:	4d62      	ldr	r5, [pc, #392]	@ (34183c74 <HAL_RCCEx_PeriphCLKConfig+0x6d8>)
34183aec:	42a9      	cmp	r1, r5
34183aee:	f001 84df 	beq.w	341854b0 <HAL_RCCEx_PeriphCLKConfig+0x1f14>
34183af2:	4d61      	ldr	r5, [pc, #388]	@ (34183c78 <HAL_RCCEx_PeriphCLKConfig+0x6dc>)
34183af4:	42a9      	cmp	r1, r5
34183af6:	f000 8594 	beq.w	34184622 <HAL_RCCEx_PeriphCLKConfig+0x1086>
34183afa:	4e50      	ldr	r6, [pc, #320]	@ (34183c3c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183afc:	b2cf      	uxtb	r7, r1
34183afe:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183b02:	59bd      	ldr	r5, [r7, r6]
34183b04:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183b08:	fa0c fc0e 	lsl.w	ip, ip, lr
34183b0c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183b10:	ea25 050c 	bic.w	r5, r5, ip
34183b14:	fa01 f10e 	lsl.w	r1, r1, lr
34183b18:	4329      	orrs	r1, r5
34183b1a:	51b9      	str	r1, [r7, r6]
34183b1c:	035e      	lsls	r6, r3, #13
34183b1e:	d51d      	bpl.n	34183b5c <HAL_RCCEx_PeriphCLKConfig+0x5c0>
34183b20:	f8d4 1100 	ldr.w	r1, [r4, #256]	@ 0x100
34183b24:	4d55      	ldr	r5, [pc, #340]	@ (34183c7c <HAL_RCCEx_PeriphCLKConfig+0x6e0>)
34183b26:	42a9      	cmp	r1, r5
34183b28:	f000 8790 	beq.w	34184a4c <HAL_RCCEx_PeriphCLKConfig+0x14b0>
34183b2c:	4d54      	ldr	r5, [pc, #336]	@ (34183c80 <HAL_RCCEx_PeriphCLKConfig+0x6e4>)
34183b2e:	42a9      	cmp	r1, r5
34183b30:	d103      	bne.n	34183b3a <HAL_RCCEx_PeriphCLKConfig+0x59e>
34183b32:	2640      	movs	r6, #64	@ 0x40
34183b34:	4d3d      	ldr	r5, [pc, #244]	@ (34183c2c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183b36:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183b3a:	4e40      	ldr	r6, [pc, #256]	@ (34183c3c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183b3c:	b2cf      	uxtb	r7, r1
34183b3e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183b42:	59bd      	ldr	r5, [r7, r6]
34183b44:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183b48:	fa0c fc0e 	lsl.w	ip, ip, lr
34183b4c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183b50:	ea25 050c 	bic.w	r5, r5, ip
34183b54:	fa01 f10e 	lsl.w	r1, r1, lr
34183b58:	4329      	orrs	r1, r5
34183b5a:	51b9      	str	r1, [r7, r6]
34183b5c:	031d      	lsls	r5, r3, #12
34183b5e:	d51d      	bpl.n	34183b9c <HAL_RCCEx_PeriphCLKConfig+0x600>
34183b60:	f8d4 1104 	ldr.w	r1, [r4, #260]	@ 0x104
34183b64:	4d47      	ldr	r5, [pc, #284]	@ (34183c84 <HAL_RCCEx_PeriphCLKConfig+0x6e8>)
34183b66:	42a9      	cmp	r1, r5
34183b68:	f001 8019 	beq.w	34184b9e <HAL_RCCEx_PeriphCLKConfig+0x1602>
34183b6c:	4d46      	ldr	r5, [pc, #280]	@ (34183c88 <HAL_RCCEx_PeriphCLKConfig+0x6ec>)
34183b6e:	42a9      	cmp	r1, r5
34183b70:	d103      	bne.n	34183b7a <HAL_RCCEx_PeriphCLKConfig+0x5de>
34183b72:	2640      	movs	r6, #64	@ 0x40
34183b74:	4d2d      	ldr	r5, [pc, #180]	@ (34183c2c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183b76:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183b7a:	4e30      	ldr	r6, [pc, #192]	@ (34183c3c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183b7c:	b2cf      	uxtb	r7, r1
34183b7e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183b82:	59bd      	ldr	r5, [r7, r6]
34183b84:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183b88:	fa0c fc0e 	lsl.w	ip, ip, lr
34183b8c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183b90:	ea25 050c 	bic.w	r5, r5, ip
34183b94:	fa01 f10e 	lsl.w	r1, r1, lr
34183b98:	4329      	orrs	r1, r5
34183b9a:	51b9      	str	r1, [r7, r6]
34183b9c:	02d8      	lsls	r0, r3, #11
34183b9e:	d51d      	bpl.n	34183bdc <HAL_RCCEx_PeriphCLKConfig+0x640>
34183ba0:	f8d4 1108 	ldr.w	r1, [r4, #264]	@ 0x108
34183ba4:	4d39      	ldr	r5, [pc, #228]	@ (34183c8c <HAL_RCCEx_PeriphCLKConfig+0x6f0>)
34183ba6:	42a9      	cmp	r1, r5
34183ba8:	f000 878f 	beq.w	34184aca <HAL_RCCEx_PeriphCLKConfig+0x152e>
34183bac:	4d38      	ldr	r5, [pc, #224]	@ (34183c90 <HAL_RCCEx_PeriphCLKConfig+0x6f4>)
34183bae:	42a9      	cmp	r1, r5
34183bb0:	d103      	bne.n	34183bba <HAL_RCCEx_PeriphCLKConfig+0x61e>
34183bb2:	2640      	movs	r6, #64	@ 0x40
34183bb4:	4d1d      	ldr	r5, [pc, #116]	@ (34183c2c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183bb6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183bba:	4e20      	ldr	r6, [pc, #128]	@ (34183c3c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183bbc:	b2cf      	uxtb	r7, r1
34183bbe:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183bc2:	59bd      	ldr	r5, [r7, r6]
34183bc4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183bc8:	fa0c fc0e 	lsl.w	ip, ip, lr
34183bcc:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183bd0:	ea25 050c 	bic.w	r5, r5, ip
34183bd4:	fa01 f10e 	lsl.w	r1, r1, lr
34183bd8:	4329      	orrs	r1, r5
34183bda:	51b9      	str	r1, [r7, r6]
34183bdc:	0299      	lsls	r1, r3, #10
34183bde:	d51d      	bpl.n	34183c1c <HAL_RCCEx_PeriphCLKConfig+0x680>
34183be0:	f8d4 110c 	ldr.w	r1, [r4, #268]	@ 0x10c
34183be4:	4d2b      	ldr	r5, [pc, #172]	@ (34183c94 <HAL_RCCEx_PeriphCLKConfig+0x6f8>)
34183be6:	42a9      	cmp	r1, r5
34183be8:	f000 85f4 	beq.w	341847d4 <HAL_RCCEx_PeriphCLKConfig+0x1238>
34183bec:	4d2a      	ldr	r5, [pc, #168]	@ (34183c98 <HAL_RCCEx_PeriphCLKConfig+0x6fc>)
34183bee:	42a9      	cmp	r1, r5
34183bf0:	d103      	bne.n	34183bfa <HAL_RCCEx_PeriphCLKConfig+0x65e>
34183bf2:	2640      	movs	r6, #64	@ 0x40
34183bf4:	4d0d      	ldr	r5, [pc, #52]	@ (34183c2c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183bf6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183bfa:	4e10      	ldr	r6, [pc, #64]	@ (34183c3c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183bfc:	b2cf      	uxtb	r7, r1
34183bfe:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183c02:	59bd      	ldr	r5, [r7, r6]
34183c04:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183c08:	fa0c fc0e 	lsl.w	ip, ip, lr
34183c0c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183c10:	ea25 050c 	bic.w	r5, r5, ip
34183c14:	fa01 f10e 	lsl.w	r1, r1, lr
34183c18:	4329      	orrs	r1, r5
34183c1a:	51b9      	str	r1, [r7, r6]
34183c1c:	025f      	lsls	r7, r3, #9
34183c1e:	d559      	bpl.n	34183cd4 <HAL_RCCEx_PeriphCLKConfig+0x738>
34183c20:	f8d4 1110 	ldr.w	r1, [r4, #272]	@ 0x110
34183c24:	4d1d      	ldr	r5, [pc, #116]	@ (34183c9c <HAL_RCCEx_PeriphCLKConfig+0x700>)
34183c26:	42a9      	cmp	r1, r5
34183c28:	e03a      	b.n	34183ca0 <HAL_RCCEx_PeriphCLKConfig+0x704>
34183c2a:	bf00      	nop
34183c2c:	56028000 	.word	0x56028000
34183c30:	0702000c 	.word	0x0702000c
34183c34:	0703000c 	.word	0x0703000c
34183c38:	0701000c 	.word	0x0701000c
34183c3c:	56028144 	.word	0x56028144
34183c40:	0702040c 	.word	0x0702040c
34183c44:	0703040c 	.word	0x0703040c
34183c48:	0701040c 	.word	0x0701040c
34183c4c:	0702080c 	.word	0x0702080c
34183c50:	0703080c 	.word	0x0703080c
34183c54:	0701080c 	.word	0x0701080c
34183c58:	07020c0c 	.word	0x07020c0c
34183c5c:	07030c0c 	.word	0x07030c0c
34183c60:	07010c0c 	.word	0x07010c0c
34183c64:	0702100c 	.word	0x0702100c
34183c68:	0703100c 	.word	0x0703100c
34183c6c:	0701100c 	.word	0x0701100c
34183c70:	0702140c 	.word	0x0702140c
34183c74:	0703140c 	.word	0x0703140c
34183c78:	0701140c 	.word	0x0701140c
34183c7c:	0702082c 	.word	0x0702082c
34183c80:	0701082c 	.word	0x0701082c
34183c84:	07020c2c 	.word	0x07020c2c
34183c88:	07010c2c 	.word	0x07010c2c
34183c8c:	0702102c 	.word	0x0702102c
34183c90:	0701102c 	.word	0x0701102c
34183c94:	0702142c 	.word	0x0702142c
34183c98:	0701142c 	.word	0x0701142c
34183c9c:	0702182c 	.word	0x0702182c
34183ca0:	f001 807b 	beq.w	34184d9a <HAL_RCCEx_PeriphCLKConfig+0x17fe>
34183ca4:	4dbf      	ldr	r5, [pc, #764]	@ (34183fa4 <HAL_RCCEx_PeriphCLKConfig+0xa08>)
34183ca6:	42a9      	cmp	r1, r5
34183ca8:	d103      	bne.n	34183cb2 <HAL_RCCEx_PeriphCLKConfig+0x716>
34183caa:	2640      	movs	r6, #64	@ 0x40
34183cac:	4dbe      	ldr	r5, [pc, #760]	@ (34183fa8 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183cae:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183cb2:	4ebe      	ldr	r6, [pc, #760]	@ (34183fac <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183cb4:	b2cf      	uxtb	r7, r1
34183cb6:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183cba:	59bd      	ldr	r5, [r7, r6]
34183cbc:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183cc0:	fa0c fc0e 	lsl.w	ip, ip, lr
34183cc4:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183cc8:	ea25 050c 	bic.w	r5, r5, ip
34183ccc:	fa01 f10e 	lsl.w	r1, r1, lr
34183cd0:	4329      	orrs	r1, r5
34183cd2:	51b9      	str	r1, [r7, r6]
34183cd4:	021e      	lsls	r6, r3, #8
34183cd6:	d515      	bpl.n	34183d04 <HAL_RCCEx_PeriphCLKConfig+0x768>
34183cd8:	f8d4 5114 	ldr.w	r5, [r4, #276]	@ 0x114
34183cdc:	f5b5 7f00 	cmp.w	r5, #512	@ 0x200
34183ce0:	f001 80c7 	beq.w	34184e72 <HAL_RCCEx_PeriphCLKConfig+0x18d6>
34183ce4:	f5b5 7f40 	cmp.w	r5, #768	@ 0x300
34183ce8:	f001 8291 	beq.w	3418520e <HAL_RCCEx_PeriphCLKConfig+0x1c72>
34183cec:	f5b5 7f80 	cmp.w	r5, #256	@ 0x100
34183cf0:	f000 84e8 	beq.w	341846c4 <HAL_RCCEx_PeriphCLKConfig+0x1128>
34183cf4:	4eac      	ldr	r6, [pc, #688]	@ (34183fa8 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183cf6:	f8d6 1178 	ldr.w	r1, [r6, #376]	@ 0x178
34183cfa:	f421 61e0 	bic.w	r1, r1, #1792	@ 0x700
34183cfe:	4329      	orrs	r1, r5
34183d00:	f8c6 1178 	str.w	r1, [r6, #376]	@ 0x178
34183d04:	01dd      	lsls	r5, r3, #7
34183d06:	d514      	bpl.n	34183d32 <HAL_RCCEx_PeriphCLKConfig+0x796>
34183d08:	f8d4 5118 	ldr.w	r5, [r4, #280]	@ 0x118
34183d0c:	f1b5 7f00 	cmp.w	r5, #33554432	@ 0x2000000
34183d10:	f000 86f0 	beq.w	34184af4 <HAL_RCCEx_PeriphCLKConfig+0x1558>
34183d14:	f1b5 7f80 	cmp.w	r5, #16777216	@ 0x1000000
34183d18:	d103      	bne.n	34183d22 <HAL_RCCEx_PeriphCLKConfig+0x786>
34183d1a:	2640      	movs	r6, #64	@ 0x40
34183d1c:	49a2      	ldr	r1, [pc, #648]	@ (34183fa8 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183d1e:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183d22:	4ea1      	ldr	r6, [pc, #644]	@ (34183fa8 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183d24:	f8d6 1150 	ldr.w	r1, [r6, #336]	@ 0x150
34183d28:	f021 7140 	bic.w	r1, r1, #50331648	@ 0x3000000
34183d2c:	4329      	orrs	r1, r5
34183d2e:	f8c6 1150 	str.w	r1, [r6, #336]	@ 0x150
34183d32:	0198      	lsls	r0, r3, #6
34183d34:	d515      	bpl.n	34183d62 <HAL_RCCEx_PeriphCLKConfig+0x7c6>
34183d36:	f8d4 511c 	ldr.w	r5, [r4, #284]	@ 0x11c
34183d3a:	f5b5 3f00 	cmp.w	r5, #131072	@ 0x20000
34183d3e:	f001 8017 	beq.w	34184d70 <HAL_RCCEx_PeriphCLKConfig+0x17d4>
34183d42:	f5b5 3f40 	cmp.w	r5, #196608	@ 0x30000
34183d46:	f001 8349 	beq.w	341853dc <HAL_RCCEx_PeriphCLKConfig+0x1e40>
34183d4a:	f5b5 3f80 	cmp.w	r5, #65536	@ 0x10000
34183d4e:	f000 84ae 	beq.w	341846ae <HAL_RCCEx_PeriphCLKConfig+0x1112>
34183d52:	4e95      	ldr	r6, [pc, #596]	@ (34183fa8 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183d54:	f8d6 1154 	ldr.w	r1, [r6, #340]	@ 0x154
34183d58:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
34183d5c:	4329      	orrs	r1, r5
34183d5e:	f8c6 1154 	str.w	r1, [r6, #340]	@ 0x154
34183d62:	0159      	lsls	r1, r3, #5
34183d64:	d512      	bpl.n	34183d8c <HAL_RCCEx_PeriphCLKConfig+0x7f0>
34183d66:	f8d4 5120 	ldr.w	r5, [r4, #288]	@ 0x120
34183d6a:	2d20      	cmp	r5, #32
34183d6c:	f001 802c 	beq.w	34184dc8 <HAL_RCCEx_PeriphCLKConfig+0x182c>
34183d70:	2d10      	cmp	r5, #16
34183d72:	d103      	bne.n	34183d7c <HAL_RCCEx_PeriphCLKConfig+0x7e0>
34183d74:	2640      	movs	r6, #64	@ 0x40
34183d76:	498c      	ldr	r1, [pc, #560]	@ (34183fa8 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183d78:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183d7c:	4e8a      	ldr	r6, [pc, #552]	@ (34183fa8 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183d7e:	f8d6 115c 	ldr.w	r1, [r6, #348]	@ 0x15c
34183d82:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
34183d86:	4329      	orrs	r1, r5
34183d88:	f8c6 115c 	str.w	r1, [r6, #348]	@ 0x15c
34183d8c:	00df      	lsls	r7, r3, #3
34183d8e:	d521      	bpl.n	34183dd4 <HAL_RCCEx_PeriphCLKConfig+0x838>
34183d90:	f8d4 1124 	ldr.w	r1, [r4, #292]	@ 0x124
34183d94:	4d86      	ldr	r5, [pc, #536]	@ (34183fb0 <HAL_RCCEx_PeriphCLKConfig+0xa14>)
34183d96:	42a9      	cmp	r1, r5
34183d98:	f001 80d2 	beq.w	34184f40 <HAL_RCCEx_PeriphCLKConfig+0x19a4>
34183d9c:	4d85      	ldr	r5, [pc, #532]	@ (34183fb4 <HAL_RCCEx_PeriphCLKConfig+0xa18>)
34183d9e:	42a9      	cmp	r1, r5
34183da0:	f001 81e1 	beq.w	34185166 <HAL_RCCEx_PeriphCLKConfig+0x1bca>
34183da4:	4d84      	ldr	r5, [pc, #528]	@ (34183fb8 <HAL_RCCEx_PeriphCLKConfig+0xa1c>)
34183da6:	42a9      	cmp	r1, r5
34183da8:	f000 8498 	beq.w	341846dc <HAL_RCCEx_PeriphCLKConfig+0x1140>
34183dac:	4e7f      	ldr	r6, [pc, #508]	@ (34183fac <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183dae:	fa5f fe81 	uxtb.w	lr, r1
34183db2:	f3c1 2704 	ubfx	r7, r1, #8, #5
34183db6:	f85e 5006 	ldr.w	r5, [lr, r6]
34183dba:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183dbe:	fa0c fc07 	lsl.w	ip, ip, r7
34183dc2:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183dc6:	ea25 0c0c 	bic.w	ip, r5, ip
34183dca:	40b9      	lsls	r1, r7
34183dcc:	ea4c 0101 	orr.w	r1, ip, r1
34183dd0:	f84e 1006 	str.w	r1, [lr, r6]
34183dd4:	009e      	lsls	r6, r3, #2
34183dd6:	d520      	bpl.n	34183e1a <HAL_RCCEx_PeriphCLKConfig+0x87e>
34183dd8:	f8d4 3128 	ldr.w	r3, [r4, #296]	@ 0x128
34183ddc:	4977      	ldr	r1, [pc, #476]	@ (34183fbc <HAL_RCCEx_PeriphCLKConfig+0xa20>)
34183dde:	428b      	cmp	r3, r1
34183de0:	f000 869f 	beq.w	34184b22 <HAL_RCCEx_PeriphCLKConfig+0x1586>
34183de4:	4976      	ldr	r1, [pc, #472]	@ (34183fc0 <HAL_RCCEx_PeriphCLKConfig+0xa24>)
34183de6:	428b      	cmp	r3, r1
34183de8:	f001 8113 	beq.w	34185012 <HAL_RCCEx_PeriphCLKConfig+0x1a76>
34183dec:	4975      	ldr	r1, [pc, #468]	@ (34183fc4 <HAL_RCCEx_PeriphCLKConfig+0xa28>)
34183dee:	428b      	cmp	r3, r1
34183df0:	f000 8441 	beq.w	34184676 <HAL_RCCEx_PeriphCLKConfig+0x10da>
34183df4:	4e6d      	ldr	r6, [pc, #436]	@ (34183fac <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183df6:	fa5f fc83 	uxtb.w	ip, r3
34183dfa:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183dfe:	f85c 1006 	ldr.w	r1, [ip, r6]
34183e02:	0e1d      	lsrs	r5, r3, #24
34183e04:	fa05 f50e 	lsl.w	r5, r5, lr
34183e08:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183e0c:	ea21 0105 	bic.w	r1, r1, r5
34183e10:	fa03 f30e 	lsl.w	r3, r3, lr
34183e14:	430b      	orrs	r3, r1
34183e16:	f84c 3006 	str.w	r3, [ip, r6]
34183e1a:	07d5      	lsls	r5, r2, #31
34183e1c:	d512      	bpl.n	34183e44 <HAL_RCCEx_PeriphCLKConfig+0x8a8>
34183e1e:	f8d4 114c 	ldr.w	r1, [r4, #332]	@ 0x14c
34183e22:	2902      	cmp	r1, #2
34183e24:	f000 84eb 	beq.w	341847fe <HAL_RCCEx_PeriphCLKConfig+0x1262>
34183e28:	2903      	cmp	r1, #3
34183e2a:	f001 82ec 	beq.w	34185406 <HAL_RCCEx_PeriphCLKConfig+0x1e6a>
34183e2e:	2901      	cmp	r1, #1
34183e30:	f000 8437 	beq.w	341846a2 <HAL_RCCEx_PeriphCLKConfig+0x1106>
34183e34:	4d5c      	ldr	r5, [pc, #368]	@ (34183fa8 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183e36:	f8d5 3164 	ldr.w	r3, [r5, #356]	@ 0x164
34183e3a:	f023 0307 	bic.w	r3, r3, #7
34183e3e:	430b      	orrs	r3, r1
34183e40:	f8c5 3164 	str.w	r3, [r5, #356]	@ 0x164
34183e44:	0790      	lsls	r0, r2, #30
34183e46:	d520      	bpl.n	34183e8a <HAL_RCCEx_PeriphCLKConfig+0x8ee>
34183e48:	f8d4 3134 	ldr.w	r3, [r4, #308]	@ 0x134
34183e4c:	495e      	ldr	r1, [pc, #376]	@ (34183fc8 <HAL_RCCEx_PeriphCLKConfig+0xa2c>)
34183e4e:	428b      	cmp	r3, r1
34183e50:	f000 87d1 	beq.w	34184df6 <HAL_RCCEx_PeriphCLKConfig+0x185a>
34183e54:	495d      	ldr	r1, [pc, #372]	@ (34183fcc <HAL_RCCEx_PeriphCLKConfig+0xa30>)
34183e56:	428b      	cmp	r3, r1
34183e58:	f001 81ee 	beq.w	34185238 <HAL_RCCEx_PeriphCLKConfig+0x1c9c>
34183e5c:	495c      	ldr	r1, [pc, #368]	@ (34183fd0 <HAL_RCCEx_PeriphCLKConfig+0xa34>)
34183e5e:	428b      	cmp	r3, r1
34183e60:	f000 8414 	beq.w	3418468c <HAL_RCCEx_PeriphCLKConfig+0x10f0>
34183e64:	4e51      	ldr	r6, [pc, #324]	@ (34183fac <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183e66:	fa5f fc83 	uxtb.w	ip, r3
34183e6a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183e6e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183e72:	0e1d      	lsrs	r5, r3, #24
34183e74:	fa05 f50e 	lsl.w	r5, r5, lr
34183e78:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183e7c:	ea21 0105 	bic.w	r1, r1, r5
34183e80:	fa03 f30e 	lsl.w	r3, r3, lr
34183e84:	430b      	orrs	r3, r1
34183e86:	f84c 3006 	str.w	r3, [ip, r6]
34183e8a:	0751      	lsls	r1, r2, #29
34183e8c:	d520      	bpl.n	34183ed0 <HAL_RCCEx_PeriphCLKConfig+0x934>
34183e8e:	f8d4 3138 	ldr.w	r3, [r4, #312]	@ 0x138
34183e92:	4950      	ldr	r1, [pc, #320]	@ (34183fd4 <HAL_RCCEx_PeriphCLKConfig+0xa38>)
34183e94:	428b      	cmp	r3, r1
34183e96:	f001 8001 	beq.w	34184e9c <HAL_RCCEx_PeriphCLKConfig+0x1900>
34183e9a:	494f      	ldr	r1, [pc, #316]	@ (34183fd8 <HAL_RCCEx_PeriphCLKConfig+0xa3c>)
34183e9c:	428b      	cmp	r3, r1
34183e9e:	f001 8177 	beq.w	34185190 <HAL_RCCEx_PeriphCLKConfig+0x1bf4>
34183ea2:	494e      	ldr	r1, [pc, #312]	@ (34183fdc <HAL_RCCEx_PeriphCLKConfig+0xa40>)
34183ea4:	428b      	cmp	r3, r1
34183ea6:	f000 8413 	beq.w	341846d0 <HAL_RCCEx_PeriphCLKConfig+0x1134>
34183eaa:	4e40      	ldr	r6, [pc, #256]	@ (34183fac <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183eac:	fa5f fc83 	uxtb.w	ip, r3
34183eb0:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183eb4:	f85c 1006 	ldr.w	r1, [ip, r6]
34183eb8:	0e1d      	lsrs	r5, r3, #24
34183eba:	fa05 f50e 	lsl.w	r5, r5, lr
34183ebe:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183ec2:	ea21 0105 	bic.w	r1, r1, r5
34183ec6:	fa03 f30e 	lsl.w	r3, r3, lr
34183eca:	430b      	orrs	r3, r1
34183ecc:	f84c 3006 	str.w	r3, [ip, r6]
34183ed0:	0713      	lsls	r3, r2, #28
34183ed2:	d520      	bpl.n	34183f16 <HAL_RCCEx_PeriphCLKConfig+0x97a>
34183ed4:	f8d4 313c 	ldr.w	r3, [r4, #316]	@ 0x13c
34183ed8:	4941      	ldr	r1, [pc, #260]	@ (34183fe0 <HAL_RCCEx_PeriphCLKConfig+0xa44>)
34183eda:	428b      	cmp	r3, r1
34183edc:	f000 84a3 	beq.w	34184826 <HAL_RCCEx_PeriphCLKConfig+0x128a>
34183ee0:	4940      	ldr	r1, [pc, #256]	@ (34183fe4 <HAL_RCCEx_PeriphCLKConfig+0xa48>)
34183ee2:	428b      	cmp	r3, r1
34183ee4:	f001 82f9 	beq.w	341854da <HAL_RCCEx_PeriphCLKConfig+0x1f3e>
34183ee8:	493f      	ldr	r1, [pc, #252]	@ (34183fe8 <HAL_RCCEx_PeriphCLKConfig+0xa4c>)
34183eea:	428b      	cmp	r3, r1
34183eec:	f000 83c9 	beq.w	34184682 <HAL_RCCEx_PeriphCLKConfig+0x10e6>
34183ef0:	4e2e      	ldr	r6, [pc, #184]	@ (34183fac <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183ef2:	fa5f fc83 	uxtb.w	ip, r3
34183ef6:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183efa:	f85c 1006 	ldr.w	r1, [ip, r6]
34183efe:	0e1d      	lsrs	r5, r3, #24
34183f00:	fa05 f50e 	lsl.w	r5, r5, lr
34183f04:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183f08:	ea21 0105 	bic.w	r1, r1, r5
34183f0c:	fa03 f30e 	lsl.w	r3, r3, lr
34183f10:	430b      	orrs	r3, r1
34183f12:	f84c 3006 	str.w	r3, [ip, r6]
34183f16:	06d7      	lsls	r7, r2, #27
34183f18:	d520      	bpl.n	34183f5c <HAL_RCCEx_PeriphCLKConfig+0x9c0>
34183f1a:	f8d4 3140 	ldr.w	r3, [r4, #320]	@ 0x140
34183f1e:	4933      	ldr	r1, [pc, #204]	@ (34183fec <HAL_RCCEx_PeriphCLKConfig+0xa50>)
34183f20:	428b      	cmp	r3, r1
34183f22:	f000 8710 	beq.w	34184d46 <HAL_RCCEx_PeriphCLKConfig+0x17aa>
34183f26:	4932      	ldr	r1, [pc, #200]	@ (34183ff0 <HAL_RCCEx_PeriphCLKConfig+0xa54>)
34183f28:	428b      	cmp	r3, r1
34183f2a:	f001 81af 	beq.w	3418528c <HAL_RCCEx_PeriphCLKConfig+0x1cf0>
34183f2e:	4931      	ldr	r1, [pc, #196]	@ (34183ff4 <HAL_RCCEx_PeriphCLKConfig+0xa58>)
34183f30:	428b      	cmp	r3, r1
34183f32:	f000 83c2 	beq.w	341846ba <HAL_RCCEx_PeriphCLKConfig+0x111e>
34183f36:	4e1d      	ldr	r6, [pc, #116]	@ (34183fac <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183f38:	fa5f fc83 	uxtb.w	ip, r3
34183f3c:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183f40:	f85c 1006 	ldr.w	r1, [ip, r6]
34183f44:	0e1d      	lsrs	r5, r3, #24
34183f46:	fa05 f50e 	lsl.w	r5, r5, lr
34183f4a:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183f4e:	ea21 0105 	bic.w	r1, r1, r5
34183f52:	fa03 f30e 	lsl.w	r3, r3, lr
34183f56:	430b      	orrs	r3, r1
34183f58:	f84c 3006 	str.w	r3, [ip, r6]
34183f5c:	0696      	lsls	r6, r2, #26
34183f5e:	d551      	bpl.n	34184004 <HAL_RCCEx_PeriphCLKConfig+0xa68>
34183f60:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34183f64:	4924      	ldr	r1, [pc, #144]	@ (34183ff8 <HAL_RCCEx_PeriphCLKConfig+0xa5c>)
34183f66:	428b      	cmp	r3, r1
34183f68:	f000 8471 	beq.w	3418484e <HAL_RCCEx_PeriphCLKConfig+0x12b2>
34183f6c:	4923      	ldr	r1, [pc, #140]	@ (34183ffc <HAL_RCCEx_PeriphCLKConfig+0xa60>)
34183f6e:	428b      	cmp	r3, r1
34183f70:	f001 82c8 	beq.w	34185504 <HAL_RCCEx_PeriphCLKConfig+0x1f68>
34183f74:	4922      	ldr	r1, [pc, #136]	@ (34184000 <HAL_RCCEx_PeriphCLKConfig+0xa64>)
34183f76:	428b      	cmp	r3, r1
34183f78:	f000 838e 	beq.w	34184698 <HAL_RCCEx_PeriphCLKConfig+0x10fc>
34183f7c:	4e0b      	ldr	r6, [pc, #44]	@ (34183fac <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183f7e:	fa5f fc83 	uxtb.w	ip, r3
34183f82:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183f86:	f85c 1006 	ldr.w	r1, [ip, r6]
34183f8a:	0e1d      	lsrs	r5, r3, #24
34183f8c:	fa05 f50e 	lsl.w	r5, r5, lr
34183f90:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183f94:	ea21 0105 	bic.w	r1, r1, r5
34183f98:	fa03 f30e 	lsl.w	r3, r3, lr
34183f9c:	430b      	orrs	r3, r1
34183f9e:	f84c 3006 	str.w	r3, [ip, r6]
34183fa2:	e02f      	b.n	34184004 <HAL_RCCEx_PeriphCLKConfig+0xa68>
34183fa4:	0701182c 	.word	0x0701182c
34183fa8:	56028000 	.word	0x56028000
34183fac:	56028144 	.word	0x56028144
34183fb0:	07021418 	.word	0x07021418
34183fb4:	07031418 	.word	0x07031418
34183fb8:	07011418 	.word	0x07011418
34183fbc:	07021818 	.word	0x07021818
34183fc0:	07031818 	.word	0x07031818
34183fc4:	07011818 	.word	0x07011818
34183fc8:	07020420 	.word	0x07020420
34183fcc:	07030420 	.word	0x07030420
34183fd0:	07010420 	.word	0x07010420
34183fd4:	07020820 	.word	0x07020820
34183fd8:	07030820 	.word	0x07030820
34183fdc:	07010820 	.word	0x07010820
34183fe0:	07020c20 	.word	0x07020c20
34183fe4:	07030c20 	.word	0x07030c20
34183fe8:	07010c20 	.word	0x07010c20
34183fec:	07021020 	.word	0x07021020
34183ff0:	07031020 	.word	0x07031020
34183ff4:	07011020 	.word	0x07011020
34183ff8:	07021420 	.word	0x07021420
34183ffc:	07031420 	.word	0x07031420
34184000:	07011420 	.word	0x07011420
34184004:	0655      	lsls	r5, r2, #25
34184006:	d520      	bpl.n	3418404a <HAL_RCCEx_PeriphCLKConfig+0xaae>
34184008:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
3418400c:	49c4      	ldr	r1, [pc, #784]	@ (34184320 <HAL_RCCEx_PeriphCLKConfig+0xd84>)
3418400e:	428b      	cmp	r3, r1
34184010:	f000 8782 	beq.w	34184f18 <HAL_RCCEx_PeriphCLKConfig+0x197c>
34184014:	49c3      	ldr	r1, [pc, #780]	@ (34184324 <HAL_RCCEx_PeriphCLKConfig+0xd88>)
34184016:	428b      	cmp	r3, r1
34184018:	f000 87a7 	beq.w	34184f6a <HAL_RCCEx_PeriphCLKConfig+0x19ce>
3418401c:	49c2      	ldr	r1, [pc, #776]	@ (34184328 <HAL_RCCEx_PeriphCLKConfig+0xd8c>)
3418401e:	428b      	cmp	r3, r1
34184020:	f000 8362 	beq.w	341846e8 <HAL_RCCEx_PeriphCLKConfig+0x114c>
34184024:	4ec1      	ldr	r6, [pc, #772]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184026:	fa5f fc83 	uxtb.w	ip, r3
3418402a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418402e:	f85c 1006 	ldr.w	r1, [ip, r6]
34184032:	0e1d      	lsrs	r5, r3, #24
34184034:	fa05 f50e 	lsl.w	r5, r5, lr
34184038:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418403c:	ea21 0105 	bic.w	r1, r1, r5
34184040:	fa03 f30e 	lsl.w	r3, r3, lr
34184044:	430b      	orrs	r3, r1
34184046:	f84c 3006 	str.w	r3, [ip, r6]
3418404a:	05d0      	lsls	r0, r2, #23
3418404c:	d520      	bpl.n	34184090 <HAL_RCCEx_PeriphCLKConfig+0xaf4>
3418404e:	f8d4 3150 	ldr.w	r3, [r4, #336]	@ 0x150
34184052:	49b7      	ldr	r1, [pc, #732]	@ (34184330 <HAL_RCCEx_PeriphCLKConfig+0xd94>)
34184054:	428b      	cmp	r3, r1
34184056:	f000 8735 	beq.w	34184ec4 <HAL_RCCEx_PeriphCLKConfig+0x1928>
3418405a:	49b6      	ldr	r1, [pc, #728]	@ (34184334 <HAL_RCCEx_PeriphCLKConfig+0xd98>)
3418405c:	428b      	cmp	r3, r1
3418405e:	f000 8799 	beq.w	34184f94 <HAL_RCCEx_PeriphCLKConfig+0x19f8>
34184062:	49b5      	ldr	r1, [pc, #724]	@ (34184338 <HAL_RCCEx_PeriphCLKConfig+0xd9c>)
34184064:	428b      	cmp	r3, r1
34184066:	f000 834f 	beq.w	34184708 <HAL_RCCEx_PeriphCLKConfig+0x116c>
3418406a:	4eb0      	ldr	r6, [pc, #704]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418406c:	fa5f fc83 	uxtb.w	ip, r3
34184070:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184074:	f85c 1006 	ldr.w	r1, [ip, r6]
34184078:	0e1d      	lsrs	r5, r3, #24
3418407a:	fa05 f50e 	lsl.w	r5, r5, lr
3418407e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184082:	ea21 0105 	bic.w	r1, r1, r5
34184086:	fa03 f30e 	lsl.w	r3, r3, lr
3418408a:	430b      	orrs	r3, r1
3418408c:	f84c 3006 	str.w	r3, [ip, r6]
34184090:	0591      	lsls	r1, r2, #22
34184092:	d520      	bpl.n	341840d6 <HAL_RCCEx_PeriphCLKConfig+0xb3a>
34184094:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
34184098:	49a8      	ldr	r1, [pc, #672]	@ (3418433c <HAL_RCCEx_PeriphCLKConfig+0xda0>)
3418409a:	428b      	cmp	r3, r1
3418409c:	f000 8372 	beq.w	34184784 <HAL_RCCEx_PeriphCLKConfig+0x11e8>
341840a0:	49a7      	ldr	r1, [pc, #668]	@ (34184340 <HAL_RCCEx_PeriphCLKConfig+0xda4>)
341840a2:	428b      	cmp	r3, r1
341840a4:	f001 809e 	beq.w	341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1c48>
341840a8:	49a6      	ldr	r1, [pc, #664]	@ (34184344 <HAL_RCCEx_PeriphCLKConfig+0xda8>)
341840aa:	428b      	cmp	r3, r1
341840ac:	f000 8340 	beq.w	34184730 <HAL_RCCEx_PeriphCLKConfig+0x1194>
341840b0:	4e9e      	ldr	r6, [pc, #632]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341840b2:	fa5f fc83 	uxtb.w	ip, r3
341840b6:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341840ba:	f85c 1006 	ldr.w	r1, [ip, r6]
341840be:	0e1d      	lsrs	r5, r3, #24
341840c0:	fa05 f50e 	lsl.w	r5, r5, lr
341840c4:	f3c3 4307 	ubfx	r3, r3, #16, #8
341840c8:	ea21 0105 	bic.w	r1, r1, r5
341840cc:	fa03 f30e 	lsl.w	r3, r3, lr
341840d0:	430b      	orrs	r3, r1
341840d2:	f84c 3006 	str.w	r3, [ip, r6]
341840d6:	0553      	lsls	r3, r2, #21
341840d8:	d520      	bpl.n	3418411c <HAL_RCCEx_PeriphCLKConfig+0xb80>
341840da:	f8d4 3158 	ldr.w	r3, [r4, #344]	@ 0x158
341840de:	499a      	ldr	r1, [pc, #616]	@ (34184348 <HAL_RCCEx_PeriphCLKConfig+0xdac>)
341840e0:	428b      	cmp	r3, r1
341840e2:	f000 86b1 	beq.w	34184e48 <HAL_RCCEx_PeriphCLKConfig+0x18ac>
341840e6:	4999      	ldr	r1, [pc, #612]	@ (3418434c <HAL_RCCEx_PeriphCLKConfig+0xdb0>)
341840e8:	428b      	cmp	r3, r1
341840ea:	f000 8768 	beq.w	34184fbe <HAL_RCCEx_PeriphCLKConfig+0x1a22>
341840ee:	4998      	ldr	r1, [pc, #608]	@ (34184350 <HAL_RCCEx_PeriphCLKConfig+0xdb4>)
341840f0:	428b      	cmp	r3, r1
341840f2:	f000 8313 	beq.w	3418471c <HAL_RCCEx_PeriphCLKConfig+0x1180>
341840f6:	4e8d      	ldr	r6, [pc, #564]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341840f8:	fa5f fc83 	uxtb.w	ip, r3
341840fc:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184100:	f85c 1006 	ldr.w	r1, [ip, r6]
34184104:	0e1d      	lsrs	r5, r3, #24
34184106:	fa05 f50e 	lsl.w	r5, r5, lr
3418410a:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418410e:	ea21 0105 	bic.w	r1, r1, r5
34184112:	fa03 f30e 	lsl.w	r3, r3, lr
34184116:	430b      	orrs	r3, r1
34184118:	f84c 3006 	str.w	r3, [ip, r6]
3418411c:	0517      	lsls	r7, r2, #20
3418411e:	d520      	bpl.n	34184162 <HAL_RCCEx_PeriphCLKConfig+0xbc6>
34184120:	f8d4 315c 	ldr.w	r3, [r4, #348]	@ 0x15c
34184124:	498b      	ldr	r1, [pc, #556]	@ (34184354 <HAL_RCCEx_PeriphCLKConfig+0xdb8>)
34184126:	428b      	cmp	r3, r1
34184128:	f000 85b9 	beq.w	34184c9e <HAL_RCCEx_PeriphCLKConfig+0x1702>
3418412c:	498a      	ldr	r1, [pc, #552]	@ (34184358 <HAL_RCCEx_PeriphCLKConfig+0xdbc>)
3418412e:	428b      	cmp	r3, r1
34184130:	f001 817d 	beq.w	3418542e <HAL_RCCEx_PeriphCLKConfig+0x1e92>
34184134:	4989      	ldr	r1, [pc, #548]	@ (3418435c <HAL_RCCEx_PeriphCLKConfig+0xdc0>)
34184136:	428b      	cmp	r3, r1
34184138:	f000 8304 	beq.w	34184744 <HAL_RCCEx_PeriphCLKConfig+0x11a8>
3418413c:	4e7b      	ldr	r6, [pc, #492]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418413e:	fa5f fc83 	uxtb.w	ip, r3
34184142:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184146:	f85c 1006 	ldr.w	r1, [ip, r6]
3418414a:	0e1d      	lsrs	r5, r3, #24
3418414c:	fa05 f50e 	lsl.w	r5, r5, lr
34184150:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184154:	ea21 0105 	bic.w	r1, r1, r5
34184158:	fa03 f30e 	lsl.w	r3, r3, lr
3418415c:	430b      	orrs	r3, r1
3418415e:	f84c 3006 	str.w	r3, [ip, r6]
34184162:	04d6      	lsls	r6, r2, #19
34184164:	d520      	bpl.n	341841a8 <HAL_RCCEx_PeriphCLKConfig+0xc0c>
34184166:	f8d4 3160 	ldr.w	r3, [r4, #352]	@ 0x160
3418416a:	497d      	ldr	r1, [pc, #500]	@ (34184360 <HAL_RCCEx_PeriphCLKConfig+0xdc4>)
3418416c:	428b      	cmp	r3, r1
3418416e:	f000 86be 	beq.w	34184eee <HAL_RCCEx_PeriphCLKConfig+0x1952>
34184172:	497c      	ldr	r1, [pc, #496]	@ (34184364 <HAL_RCCEx_PeriphCLKConfig+0xdc8>)
34184174:	428b      	cmp	r3, r1
34184176:	f000 8737 	beq.w	34184fe8 <HAL_RCCEx_PeriphCLKConfig+0x1a4c>
3418417a:	497b      	ldr	r1, [pc, #492]	@ (34184368 <HAL_RCCEx_PeriphCLKConfig+0xdcc>)
3418417c:	428b      	cmp	r3, r1
3418417e:	f000 82c8 	beq.w	34184712 <HAL_RCCEx_PeriphCLKConfig+0x1176>
34184182:	4e6a      	ldr	r6, [pc, #424]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184184:	fa5f fc83 	uxtb.w	ip, r3
34184188:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418418c:	f85c 1006 	ldr.w	r1, [ip, r6]
34184190:	0e1d      	lsrs	r5, r3, #24
34184192:	fa05 f50e 	lsl.w	r5, r5, lr
34184196:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418419a:	ea21 0105 	bic.w	r1, r1, r5
3418419e:	fa03 f30e 	lsl.w	r3, r3, lr
341841a2:	430b      	orrs	r3, r1
341841a4:	f84c 3006 	str.w	r3, [ip, r6]
341841a8:	0495      	lsls	r5, r2, #18
341841aa:	d520      	bpl.n	341841ee <HAL_RCCEx_PeriphCLKConfig+0xc52>
341841ac:	f8d4 3164 	ldr.w	r3, [r4, #356]	@ 0x164
341841b0:	496e      	ldr	r1, [pc, #440]	@ (3418436c <HAL_RCCEx_PeriphCLKConfig+0xdd0>)
341841b2:	428b      	cmp	r3, r1
341841b4:	f000 82fa 	beq.w	341847ac <HAL_RCCEx_PeriphCLKConfig+0x1210>
341841b8:	496d      	ldr	r1, [pc, #436]	@ (34184370 <HAL_RCCEx_PeriphCLKConfig+0xdd4>)
341841ba:	428b      	cmp	r3, r1
341841bc:	f001 814c 	beq.w	34185458 <HAL_RCCEx_PeriphCLKConfig+0x1ebc>
341841c0:	496c      	ldr	r1, [pc, #432]	@ (34184374 <HAL_RCCEx_PeriphCLKConfig+0xdd8>)
341841c2:	428b      	cmp	r3, r1
341841c4:	f000 82b9 	beq.w	3418473a <HAL_RCCEx_PeriphCLKConfig+0x119e>
341841c8:	4e58      	ldr	r6, [pc, #352]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341841ca:	fa5f fc83 	uxtb.w	ip, r3
341841ce:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341841d2:	f85c 1006 	ldr.w	r1, [ip, r6]
341841d6:	0e1d      	lsrs	r5, r3, #24
341841d8:	fa05 f50e 	lsl.w	r5, r5, lr
341841dc:	f3c3 4307 	ubfx	r3, r3, #16, #8
341841e0:	ea21 0105 	bic.w	r1, r1, r5
341841e4:	fa03 f30e 	lsl.w	r3, r3, lr
341841e8:	430b      	orrs	r3, r1
341841ea:	f84c 3006 	str.w	r3, [ip, r6]
341841ee:	0450      	lsls	r0, r2, #17
341841f0:	d520      	bpl.n	34184234 <HAL_RCCEx_PeriphCLKConfig+0xc98>
341841f2:	f8d4 3168 	ldr.w	r3, [r4, #360]	@ 0x168
341841f6:	4960      	ldr	r1, [pc, #384]	@ (34184378 <HAL_RCCEx_PeriphCLKConfig+0xddc>)
341841f8:	428b      	cmp	r3, r1
341841fa:	f000 8610 	beq.w	34184e1e <HAL_RCCEx_PeriphCLKConfig+0x1882>
341841fe:	495f      	ldr	r1, [pc, #380]	@ (3418437c <HAL_RCCEx_PeriphCLKConfig+0xde0>)
34184200:	428b      	cmp	r3, r1
34184202:	f000 87da 	beq.w	341851ba <HAL_RCCEx_PeriphCLKConfig+0x1c1e>
34184206:	495e      	ldr	r1, [pc, #376]	@ (34184380 <HAL_RCCEx_PeriphCLKConfig+0xde4>)
34184208:	428b      	cmp	r3, r1
3418420a:	f000 828c 	beq.w	34184726 <HAL_RCCEx_PeriphCLKConfig+0x118a>
3418420e:	4e47      	ldr	r6, [pc, #284]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184210:	fa5f fc83 	uxtb.w	ip, r3
34184214:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184218:	f85c 1006 	ldr.w	r1, [ip, r6]
3418421c:	0e1d      	lsrs	r5, r3, #24
3418421e:	fa05 f50e 	lsl.w	r5, r5, lr
34184222:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184226:	ea21 0105 	bic.w	r1, r1, r5
3418422a:	fa03 f30e 	lsl.w	r3, r3, lr
3418422e:	430b      	orrs	r3, r1
34184230:	f84c 3006 	str.w	r3, [ip, r6]
34184234:	0411      	lsls	r1, r2, #16
34184236:	d520      	bpl.n	3418427a <HAL_RCCEx_PeriphCLKConfig+0xcde>
34184238:	f8d4 316c 	ldr.w	r3, [r4, #364]	@ 0x16c
3418423c:	4951      	ldr	r1, [pc, #324]	@ (34184384 <HAL_RCCEx_PeriphCLKConfig+0xde8>)
3418423e:	428b      	cmp	r3, r1
34184240:	f000 8518 	beq.w	34184c74 <HAL_RCCEx_PeriphCLKConfig+0x16d8>
34184244:	4950      	ldr	r1, [pc, #320]	@ (34184388 <HAL_RCCEx_PeriphCLKConfig+0xdec>)
34184246:	428b      	cmp	r3, r1
34184248:	f000 8736 	beq.w	341850b8 <HAL_RCCEx_PeriphCLKConfig+0x1b1c>
3418424c:	494f      	ldr	r1, [pc, #316]	@ (3418438c <HAL_RCCEx_PeriphCLKConfig+0xdf0>)
3418424e:	428b      	cmp	r3, r1
34184250:	f000 827d 	beq.w	3418474e <HAL_RCCEx_PeriphCLKConfig+0x11b2>
34184254:	4e35      	ldr	r6, [pc, #212]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184256:	fa5f fc83 	uxtb.w	ip, r3
3418425a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418425e:	f85c 1006 	ldr.w	r1, [ip, r6]
34184262:	0e1d      	lsrs	r5, r3, #24
34184264:	fa05 f50e 	lsl.w	r5, r5, lr
34184268:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418426c:	ea21 0105 	bic.w	r1, r1, r5
34184270:	fa03 f30e 	lsl.w	r3, r3, lr
34184274:	430b      	orrs	r3, r1
34184276:	f84c 3006 	str.w	r3, [ip, r6]
3418427a:	03d3      	lsls	r3, r2, #15
3418427c:	d520      	bpl.n	341842c0 <HAL_RCCEx_PeriphCLKConfig+0xd24>
3418427e:	f8d4 3170 	ldr.w	r3, [r4, #368]	@ 0x170
34184282:	4943      	ldr	r1, [pc, #268]	@ (34184390 <HAL_RCCEx_PeriphCLKConfig+0xdf4>)
34184284:	428b      	cmp	r3, r1
34184286:	f000 834b 	beq.w	34184920 <HAL_RCCEx_PeriphCLKConfig+0x1384>
3418428a:	4942      	ldr	r1, [pc, #264]	@ (34184394 <HAL_RCCEx_PeriphCLKConfig+0xdf8>)
3418428c:	428b      	cmp	r3, r1
3418428e:	f000 8728 	beq.w	341850e2 <HAL_RCCEx_PeriphCLKConfig+0x1b46>
34184292:	4941      	ldr	r1, [pc, #260]	@ (34184398 <HAL_RCCEx_PeriphCLKConfig+0xdfc>)
34184294:	428b      	cmp	r3, r1
34184296:	f000 825f 	beq.w	34184758 <HAL_RCCEx_PeriphCLKConfig+0x11bc>
3418429a:	4e24      	ldr	r6, [pc, #144]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418429c:	fa5f fc83 	uxtb.w	ip, r3
341842a0:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341842a4:	f85c 1006 	ldr.w	r1, [ip, r6]
341842a8:	0e1d      	lsrs	r5, r3, #24
341842aa:	fa05 f50e 	lsl.w	r5, r5, lr
341842ae:	f3c3 4307 	ubfx	r3, r3, #16, #8
341842b2:	ea21 0105 	bic.w	r1, r1, r5
341842b6:	fa03 f30e 	lsl.w	r3, r3, lr
341842ba:	430b      	orrs	r3, r1
341842bc:	f84c 3006 	str.w	r3, [ip, r6]
341842c0:	0397      	lsls	r7, r2, #14
341842c2:	d520      	bpl.n	34184306 <HAL_RCCEx_PeriphCLKConfig+0xd6a>
341842c4:	f8d4 3174 	ldr.w	r3, [r4, #372]	@ 0x174
341842c8:	4934      	ldr	r1, [pc, #208]	@ (3418439c <HAL_RCCEx_PeriphCLKConfig+0xe00>)
341842ca:	428b      	cmp	r3, r1
341842cc:	f000 84fc 	beq.w	34184cc8 <HAL_RCCEx_PeriphCLKConfig+0x172c>
341842d0:	4933      	ldr	r1, [pc, #204]	@ (341843a0 <HAL_RCCEx_PeriphCLKConfig+0xe04>)
341842d2:	428b      	cmp	r3, r1
341842d4:	f000 87c5 	beq.w	34185262 <HAL_RCCEx_PeriphCLKConfig+0x1cc6>
341842d8:	4932      	ldr	r1, [pc, #200]	@ (341843a4 <HAL_RCCEx_PeriphCLKConfig+0xe08>)
341842da:	428b      	cmp	r3, r1
341842dc:	f000 8241 	beq.w	34184762 <HAL_RCCEx_PeriphCLKConfig+0x11c6>
341842e0:	4e12      	ldr	r6, [pc, #72]	@ (3418432c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341842e2:	fa5f fc83 	uxtb.w	ip, r3
341842e6:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341842ea:	f85c 1006 	ldr.w	r1, [ip, r6]
341842ee:	0e1d      	lsrs	r5, r3, #24
341842f0:	fa05 f50e 	lsl.w	r5, r5, lr
341842f4:	f3c3 4307 	ubfx	r3, r3, #16, #8
341842f8:	ea21 0105 	bic.w	r1, r1, r5
341842fc:	fa03 f30e 	lsl.w	r3, r3, lr
34184300:	430b      	orrs	r3, r1
34184302:	f84c 3006 	str.w	r3, [ip, r6]
34184306:	0356      	lsls	r6, r2, #13
34184308:	d575      	bpl.n	341843f6 <HAL_RCCEx_PeriphCLKConfig+0xe5a>
3418430a:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
3418430e:	4926      	ldr	r1, [pc, #152]	@ (341843a8 <HAL_RCCEx_PeriphCLKConfig+0xe0c>)
34184310:	428b      	cmp	r3, r1
34184312:	f000 84ee 	beq.w	34184cf2 <HAL_RCCEx_PeriphCLKConfig+0x1756>
34184316:	4925      	ldr	r1, [pc, #148]	@ (341843ac <HAL_RCCEx_PeriphCLKConfig+0xe10>)
34184318:	428b      	cmp	r3, r1
3418431a:	d14d      	bne.n	341843b8 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
3418431c:	e048      	b.n	341843b0 <HAL_RCCEx_PeriphCLKConfig+0xe14>
3418431e:	bf00      	nop
34184320:	07021820 	.word	0x07021820
34184324:	07031820 	.word	0x07031820
34184328:	07011820 	.word	0x07011820
3418432c:	56028144 	.word	0x56028144
34184330:	07020030 	.word	0x07020030
34184334:	07030030 	.word	0x07030030
34184338:	07010030 	.word	0x07010030
3418433c:	07020430 	.word	0x07020430
34184340:	07030430 	.word	0x07030430
34184344:	07010430 	.word	0x07010430
34184348:	07020830 	.word	0x07020830
3418434c:	07030830 	.word	0x07030830
34184350:	07010830 	.word	0x07010830
34184354:	07020c30 	.word	0x07020c30
34184358:	07030c30 	.word	0x07030c30
3418435c:	07010c30 	.word	0x07010c30
34184360:	07021030 	.word	0x07021030
34184364:	07031030 	.word	0x07031030
34184368:	07011030 	.word	0x07011030
3418436c:	07021430 	.word	0x07021430
34184370:	07031430 	.word	0x07031430
34184374:	07011430 	.word	0x07011430
34184378:	07021830 	.word	0x07021830
3418437c:	07031830 	.word	0x07031830
34184380:	07011830 	.word	0x07011830
34184384:	07021c30 	.word	0x07021c30
34184388:	07031c30 	.word	0x07031c30
3418438c:	07011c30 	.word	0x07011c30
34184390:	07020034 	.word	0x07020034
34184394:	07030034 	.word	0x07030034
34184398:	07010034 	.word	0x07010034
3418439c:	07020434 	.word	0x07020434
341843a0:	07030434 	.word	0x07030434
341843a4:	07010434 	.word	0x07010434
341843a8:	03020c14 	.word	0x03020c14
341843ac:	03010c14 	.word	0x03010c14
341843b0:	2540      	movs	r5, #64	@ 0x40
341843b2:	49d0      	ldr	r1, [pc, #832]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843b4:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341843b8:	4ecf      	ldr	r6, [pc, #828]	@ (341846f8 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
341843ba:	fa5f fc83 	uxtb.w	ip, r3
341843be:	f85c 1006 	ldr.w	r1, [ip, r6]
341843c2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341843c6:	f3c3 6506 	ubfx	r5, r3, #24, #7
341843ca:	fa05 f50e 	lsl.w	r5, r5, lr
341843ce:	f3c3 4307 	ubfx	r3, r3, #16, #8
341843d2:	ea21 0105 	bic.w	r1, r1, r5
341843d6:	fa03 f30e 	lsl.w	r3, r3, lr
341843da:	430b      	orrs	r3, r1
341843dc:	f84c 3006 	str.w	r3, [ip, r6]
341843e0:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
341843e4:	49c3      	ldr	r1, [pc, #780]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843e6:	2b00      	cmp	r3, #0
341843e8:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
341843ea:	bfb4      	ite	lt
341843ec:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
341843f0:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
341843f4:	654b      	str	r3, [r1, #84]	@ 0x54
341843f6:	02d5      	lsls	r5, r2, #11
341843f8:	d52b      	bpl.n	34184452 <HAL_RCCEx_PeriphCLKConfig+0xeb6>
341843fa:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
341843fe:	49bf      	ldr	r1, [pc, #764]	@ (341846fc <HAL_RCCEx_PeriphCLKConfig+0x1160>)
34184400:	428b      	cmp	r3, r1
34184402:	f000 848b 	beq.w	34184d1c <HAL_RCCEx_PeriphCLKConfig+0x1780>
34184406:	49be      	ldr	r1, [pc, #760]	@ (34184700 <HAL_RCCEx_PeriphCLKConfig+0x1164>)
34184408:	428b      	cmp	r3, r1
3418440a:	d103      	bne.n	34184414 <HAL_RCCEx_PeriphCLKConfig+0xe78>
3418440c:	2540      	movs	r5, #64	@ 0x40
3418440e:	49b9      	ldr	r1, [pc, #740]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184410:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184414:	4eb8      	ldr	r6, [pc, #736]	@ (341846f8 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34184416:	fa5f fc83 	uxtb.w	ip, r3
3418441a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418441e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184422:	f3c3 6506 	ubfx	r5, r3, #24, #7
34184426:	fa05 f50e 	lsl.w	r5, r5, lr
3418442a:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418442e:	ea21 0105 	bic.w	r1, r1, r5
34184432:	fa03 f30e 	lsl.w	r3, r3, lr
34184436:	430b      	orrs	r3, r1
34184438:	f84c 3006 	str.w	r3, [ip, r6]
3418443c:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34184440:	49ac      	ldr	r1, [pc, #688]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184442:	2b00      	cmp	r3, #0
34184444:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34184446:	bfb4      	ite	lt
34184448:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
3418444c:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34184450:	654b      	str	r3, [r1, #84]	@ 0x54
34184452:	0310      	lsls	r0, r2, #12
34184454:	d520      	bpl.n	34184498 <HAL_RCCEx_PeriphCLKConfig+0xefc>
34184456:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
3418445a:	4ea7      	ldr	r6, [pc, #668]	@ (341846f8 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
3418445c:	fa5f fc83 	uxtb.w	ip, r3
34184460:	f85c 1006 	ldr.w	r1, [ip, r6]
34184464:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184468:	f3c3 6506 	ubfx	r5, r3, #24, #7
3418446c:	fa05 f50e 	lsl.w	r5, r5, lr
34184470:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184474:	ea21 0105 	bic.w	r1, r1, r5
34184478:	fa03 f30e 	lsl.w	r3, r3, lr
3418447c:	430b      	orrs	r3, r1
3418447e:	f84c 3006 	str.w	r3, [ip, r6]
34184482:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34184486:	499b      	ldr	r1, [pc, #620]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184488:	2b00      	cmp	r3, #0
3418448a:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
3418448c:	bfb4      	ite	lt
3418448e:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34184492:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34184496:	654b      	str	r3, [r1, #84]	@ 0x54
34184498:	0291      	lsls	r1, r2, #10
3418449a:	d520      	bpl.n	341844de <HAL_RCCEx_PeriphCLKConfig+0xf42>
3418449c:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
341844a0:	4e95      	ldr	r6, [pc, #596]	@ (341846f8 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
341844a2:	fa5f fc83 	uxtb.w	ip, r3
341844a6:	f85c 1006 	ldr.w	r1, [ip, r6]
341844aa:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341844ae:	f3c3 6506 	ubfx	r5, r3, #24, #7
341844b2:	fa05 f50e 	lsl.w	r5, r5, lr
341844b6:	f3c3 4307 	ubfx	r3, r3, #16, #8
341844ba:	ea21 0105 	bic.w	r1, r1, r5
341844be:	fa03 f30e 	lsl.w	r3, r3, lr
341844c2:	430b      	orrs	r3, r1
341844c4:	f84c 3006 	str.w	r3, [ip, r6]
341844c8:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
341844cc:	4989      	ldr	r1, [pc, #548]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341844ce:	2b00      	cmp	r3, #0
341844d0:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
341844d2:	bfb4      	ite	lt
341844d4:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
341844d8:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
341844dc:	654b      	str	r3, [r1, #84]	@ 0x54
341844de:	0613      	lsls	r3, r2, #24
341844e0:	d508      	bpl.n	341844f4 <HAL_RCCEx_PeriphCLKConfig+0xf58>
341844e2:	4a84      	ldr	r2, [pc, #528]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341844e4:	f8d4 118c 	ldr.w	r1, [r4, #396]	@ 0x18c
341844e8:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341844ea:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
341844ee:	ea43 6301 	orr.w	r3, r3, r1, lsl #24
341844f2:	6253      	str	r3, [r2, #36]	@ 0x24
341844f4:	4640      	mov	r0, r8
341844f6:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
341844fa:	f400 7540 	and.w	r5, r0, #768	@ 0x300
341844fe:	428d      	cmp	r5, r1
34184500:	f43f a85e 	beq.w	341835c0 <HAL_RCCEx_PeriphCLKConfig+0x24>
34184504:	497f      	ldr	r1, [pc, #508]	@ (34184704 <HAL_RCCEx_PeriphCLKConfig+0x1168>)
34184506:	6acd      	ldr	r5, [r1, #44]	@ 0x2c
34184508:	f045 0501 	orr.w	r5, r5, #1
3418450c:	62cd      	str	r5, [r1, #44]	@ 0x2c
3418450e:	6ac9      	ldr	r1, [r1, #44]	@ 0x2c
34184510:	07cd      	lsls	r5, r1, #31
34184512:	f53f a855 	bmi.w	341835c0 <HAL_RCCEx_PeriphCLKConfig+0x24>
34184516:	f04f 0801 	mov.w	r8, #1
3418451a:	f7ff b865 	b.w	341835e8 <HAL_RCCEx_PeriphCLKConfig+0x4c>
3418451e:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184522:	4d74      	ldr	r5, [pc, #464]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184524:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184526:	f8d5 10e8 	ldr.w	r1, [r5, #232]	@ 0xe8
3418452a:	6d20      	ldr	r0, [r4, #80]	@ 0x50
3418452c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184530:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184534:	3f01      	subs	r7, #1
34184536:	4301      	orrs	r1, r0
34184538:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418453c:	f8c5 10e8 	str.w	r1, [r5, #232]	@ 0xe8
34184540:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34184544:	f7ff b873 	b.w	3418362e <HAL_RCCEx_PeriphCLKConfig+0x92>
34184548:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418454c:	4d69      	ldr	r5, [pc, #420]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418454e:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184550:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34184554:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184556:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418455a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418455e:	3f01      	subs	r7, #1
34184560:	4301      	orrs	r1, r0
34184562:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184566:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
3418456a:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
3418456e:	f7ff b85e 	b.w	3418362e <HAL_RCCEx_PeriphCLKConfig+0x92>
34184572:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34184576:	4d5f      	ldr	r5, [pc, #380]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184578:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
3418457c:	f8d5 1110 	ldr.w	r1, [r5, #272]	@ 0x110
34184580:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
34184584:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184588:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418458c:	3f01      	subs	r7, #1
3418458e:	4301      	orrs	r1, r0
34184590:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184594:	f8c5 1110 	str.w	r1, [r5, #272]	@ 0x110
34184598:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
3418459c:	f7ff b847 	b.w	3418362e <HAL_RCCEx_PeriphCLKConfig+0x92>
341845a0:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
341845a4:	4d53      	ldr	r5, [pc, #332]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845a6:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
341845aa:	f8d5 110c 	ldr.w	r1, [r5, #268]	@ 0x10c
341845ae:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
341845b2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341845b6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845ba:	3f01      	subs	r7, #1
341845bc:	4301      	orrs	r1, r0
341845be:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341845c2:	f8c5 110c 	str.w	r1, [r5, #268]	@ 0x10c
341845c6:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
341845ca:	f7ff b830 	b.w	3418362e <HAL_RCCEx_PeriphCLKConfig+0x92>
341845ce:	2640      	movs	r6, #64	@ 0x40
341845d0:	4d48      	ldr	r5, [pc, #288]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845d2:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341845d6:	f7ff b9eb 	b.w	341839b0 <HAL_RCCEx_PeriphCLKConfig+0x414>
341845da:	2640      	movs	r6, #64	@ 0x40
341845dc:	4d45      	ldr	r5, [pc, #276]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845de:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341845e2:	f7ff ba69 	b.w	34183ab8 <HAL_RCCEx_PeriphCLKConfig+0x51c>
341845e6:	2640      	movs	r6, #64	@ 0x40
341845e8:	4d42      	ldr	r5, [pc, #264]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845ea:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341845ee:	f7ff ba21 	b.w	34183a34 <HAL_RCCEx_PeriphCLKConfig+0x498>
341845f2:	2640      	movs	r6, #64	@ 0x40
341845f4:	4d3f      	ldr	r5, [pc, #252]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845f6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341845fa:	f7ff b9fa 	b.w	341839f2 <HAL_RCCEx_PeriphCLKConfig+0x456>
341845fe:	2640      	movs	r6, #64	@ 0x40
34184600:	4d3c      	ldr	r5, [pc, #240]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184602:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184606:	f7ff b8a2 	b.w	3418374e <HAL_RCCEx_PeriphCLKConfig+0x1b2>
3418460a:	2640      	movs	r6, #64	@ 0x40
3418460c:	4d39      	ldr	r5, [pc, #228]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418460e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184612:	f7ff b866 	b.w	341836e2 <HAL_RCCEx_PeriphCLKConfig+0x146>
34184616:	2640      	movs	r6, #64	@ 0x40
34184618:	4936      	ldr	r1, [pc, #216]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418461a:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418461e:	f7ff b8d5 	b.w	341837cc <HAL_RCCEx_PeriphCLKConfig+0x230>
34184622:	2640      	movs	r6, #64	@ 0x40
34184624:	4d33      	ldr	r5, [pc, #204]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184626:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418462a:	f7ff ba66 	b.w	34183afa <HAL_RCCEx_PeriphCLKConfig+0x55e>
3418462e:	2640      	movs	r6, #64	@ 0x40
34184630:	4d30      	ldr	r5, [pc, #192]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184632:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184636:	f7ff b812 	b.w	3418365e <HAL_RCCEx_PeriphCLKConfig+0xc2>
3418463a:	2640      	movs	r6, #64	@ 0x40
3418463c:	4d2d      	ldr	r5, [pc, #180]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418463e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184642:	f7ff b82d 	b.w	341836a0 <HAL_RCCEx_PeriphCLKConfig+0x104>
34184646:	2640      	movs	r6, #64	@ 0x40
34184648:	4d2a      	ldr	r5, [pc, #168]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418464a:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418464e:	f7ff b89f 	b.w	34183790 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34184652:	2640      	movs	r6, #64	@ 0x40
34184654:	4d27      	ldr	r5, [pc, #156]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184656:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418465a:	f7ff ba0c 	b.w	34183a76 <HAL_RCCEx_PeriphCLKConfig+0x4da>
3418465e:	2640      	movs	r6, #64	@ 0x40
34184660:	4924      	ldr	r1, [pc, #144]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184662:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34184666:	f7ff b85a 	b.w	3418371e <HAL_RCCEx_PeriphCLKConfig+0x182>
3418466a:	2640      	movs	r6, #64	@ 0x40
3418466c:	4921      	ldr	r1, [pc, #132]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418466e:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34184672:	f7ff b8c8 	b.w	34183806 <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184676:	2540      	movs	r5, #64	@ 0x40
34184678:	491e      	ldr	r1, [pc, #120]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418467a:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418467e:	f7ff bbb9 	b.w	34183df4 <HAL_RCCEx_PeriphCLKConfig+0x858>
34184682:	2540      	movs	r5, #64	@ 0x40
34184684:	491b      	ldr	r1, [pc, #108]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184686:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418468a:	e431      	b.n	34183ef0 <HAL_RCCEx_PeriphCLKConfig+0x954>
3418468c:	2540      	movs	r5, #64	@ 0x40
3418468e:	4919      	ldr	r1, [pc, #100]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184690:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184694:	f7ff bbe6 	b.w	34183e64 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34184698:	2540      	movs	r5, #64	@ 0x40
3418469a:	4916      	ldr	r1, [pc, #88]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418469c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341846a0:	e46c      	b.n	34183f7c <HAL_RCCEx_PeriphCLKConfig+0x9e0>
341846a2:	2540      	movs	r5, #64	@ 0x40
341846a4:	4b13      	ldr	r3, [pc, #76]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846a6:	f8c3 5a48 	str.w	r5, [r3, #2632]	@ 0xa48
341846aa:	f7ff bbc3 	b.w	34183e34 <HAL_RCCEx_PeriphCLKConfig+0x898>
341846ae:	2640      	movs	r6, #64	@ 0x40
341846b0:	4910      	ldr	r1, [pc, #64]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846b2:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341846b6:	f7ff bb4c 	b.w	34183d52 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
341846ba:	2540      	movs	r5, #64	@ 0x40
341846bc:	490d      	ldr	r1, [pc, #52]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846be:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341846c2:	e438      	b.n	34183f36 <HAL_RCCEx_PeriphCLKConfig+0x99a>
341846c4:	2640      	movs	r6, #64	@ 0x40
341846c6:	490b      	ldr	r1, [pc, #44]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846c8:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341846cc:	f7ff bb12 	b.w	34183cf4 <HAL_RCCEx_PeriphCLKConfig+0x758>
341846d0:	2540      	movs	r5, #64	@ 0x40
341846d2:	4908      	ldr	r1, [pc, #32]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846d4:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341846d8:	f7ff bbe7 	b.w	34183eaa <HAL_RCCEx_PeriphCLKConfig+0x90e>
341846dc:	2640      	movs	r6, #64	@ 0x40
341846de:	4d05      	ldr	r5, [pc, #20]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846e0:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341846e4:	f7ff bb62 	b.w	34183dac <HAL_RCCEx_PeriphCLKConfig+0x810>
341846e8:	2540      	movs	r5, #64	@ 0x40
341846ea:	4902      	ldr	r1, [pc, #8]	@ (341846f4 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846ec:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341846f0:	e498      	b.n	34184024 <HAL_RCCEx_PeriphCLKConfig+0xa88>
341846f2:	bf00      	nop
341846f4:	56028000 	.word	0x56028000
341846f8:	56028144 	.word	0x56028144
341846fc:	03021414 	.word	0x03021414
34184700:	03011414 	.word	0x03011414
34184704:	56024800 	.word	0x56024800
34184708:	2540      	movs	r5, #64	@ 0x40
3418470a:	49cf      	ldr	r1, [pc, #828]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418470c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184710:	e4ab      	b.n	3418406a <HAL_RCCEx_PeriphCLKConfig+0xace>
34184712:	2540      	movs	r5, #64	@ 0x40
34184714:	49cc      	ldr	r1, [pc, #816]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184716:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418471a:	e532      	b.n	34184182 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
3418471c:	2540      	movs	r5, #64	@ 0x40
3418471e:	49ca      	ldr	r1, [pc, #808]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184720:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184724:	e4e7      	b.n	341840f6 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184726:	2540      	movs	r5, #64	@ 0x40
34184728:	49c7      	ldr	r1, [pc, #796]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418472a:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418472e:	e56e      	b.n	3418420e <HAL_RCCEx_PeriphCLKConfig+0xc72>
34184730:	2540      	movs	r5, #64	@ 0x40
34184732:	49c5      	ldr	r1, [pc, #788]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184734:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184738:	e4ba      	b.n	341840b0 <HAL_RCCEx_PeriphCLKConfig+0xb14>
3418473a:	2540      	movs	r5, #64	@ 0x40
3418473c:	49c2      	ldr	r1, [pc, #776]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418473e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184742:	e541      	b.n	341841c8 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34184744:	2540      	movs	r5, #64	@ 0x40
34184746:	49c0      	ldr	r1, [pc, #768]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184748:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418474c:	e4f6      	b.n	3418413c <HAL_RCCEx_PeriphCLKConfig+0xba0>
3418474e:	2540      	movs	r5, #64	@ 0x40
34184750:	49bd      	ldr	r1, [pc, #756]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184752:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184756:	e57d      	b.n	34184254 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34184758:	2540      	movs	r5, #64	@ 0x40
3418475a:	49bb      	ldr	r1, [pc, #748]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418475c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184760:	e59b      	b.n	3418429a <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34184762:	2540      	movs	r5, #64	@ 0x40
34184764:	49b8      	ldr	r1, [pc, #736]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184766:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418476a:	e5b9      	b.n	341842e0 <HAL_RCCEx_PeriphCLKConfig+0xd44>
3418476c:	4db6      	ldr	r5, [pc, #728]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418476e:	f420 7040 	bic.w	r0, r0, #768	@ 0x300
34184772:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34184776:	f421 317c 	bic.w	r1, r1, #258048	@ 0x3f000
3418477a:	4308      	orrs	r0, r1
3418477c:	f8c5 015c 	str.w	r0, [r5, #348]	@ 0x15c
34184780:	f7fe bf28 	b.w	341835d4 <HAL_RCCEx_PeriphCLKConfig+0x38>
34184784:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184788:	4daf      	ldr	r5, [pc, #700]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418478a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418478c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184790:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184792:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184796:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418479a:	3e01      	subs	r6, #1
3418479c:	4301      	orrs	r1, r0
3418479e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341847a2:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341847a6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341847aa:	e481      	b.n	341840b0 <HAL_RCCEx_PeriphCLKConfig+0xb14>
341847ac:	f44f 7780 	mov.w	r7, #256	@ 0x100
341847b0:	4da5      	ldr	r5, [pc, #660]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847b2:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341847b4:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341847b8:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341847ba:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341847be:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341847c2:	3e01      	subs	r6, #1
341847c4:	4301      	orrs	r1, r0
341847c6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341847ca:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341847ce:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341847d2:	e4f9      	b.n	341841c8 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
341847d4:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341847d8:	4e9b      	ldr	r6, [pc, #620]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847da:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341847dc:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341847e0:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341847e2:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341847e6:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341847ea:	3f01      	subs	r7, #1
341847ec:	4305      	orrs	r5, r0
341847ee:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341847f2:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341847f6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341847fa:	f7ff b9fe 	b.w	34183bfa <HAL_RCCEx_PeriphCLKConfig+0x65e>
341847fe:	2740      	movs	r7, #64	@ 0x40
34184800:	4d91      	ldr	r5, [pc, #580]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184802:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
34184804:	f8d5 30dc 	ldr.w	r3, [r5, #220]	@ 0xdc
34184808:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
3418480a:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
3418480e:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
34184812:	3e01      	subs	r6, #1
34184814:	4303      	orrs	r3, r0
34184816:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
3418481a:	f8c5 30dc 	str.w	r3, [r5, #220]	@ 0xdc
3418481e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184822:	f7ff bb07 	b.w	34183e34 <HAL_RCCEx_PeriphCLKConfig+0x898>
34184826:	2780      	movs	r7, #128	@ 0x80
34184828:	4d87      	ldr	r5, [pc, #540]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418482a:	6c66      	ldr	r6, [r4, #68]	@ 0x44
3418482c:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184830:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184832:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184836:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418483a:	3e01      	subs	r6, #1
3418483c:	4301      	orrs	r1, r0
3418483e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184842:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184846:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418484a:	f7ff bb51 	b.w	34183ef0 <HAL_RCCEx_PeriphCLKConfig+0x954>
3418484e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184852:	4d7d      	ldr	r5, [pc, #500]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184854:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184856:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418485a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418485c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184860:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184864:	3e01      	subs	r6, #1
34184866:	4301      	orrs	r1, r0
34184868:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418486c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184870:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184874:	f7ff bb82 	b.w	34183f7c <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34184878:	f04f 0c08 	mov.w	ip, #8
3418487c:	4e72      	ldr	r6, [pc, #456]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418487e:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184880:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184884:	6a20      	ldr	r0, [r4, #32]
34184886:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418488a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418488e:	3f01      	subs	r7, #1
34184890:	4305      	orrs	r5, r0
34184892:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184896:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
3418489a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418489e:	f7fe bf77 	b.w	34183790 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
341848a2:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341848a6:	4e68      	ldr	r6, [pc, #416]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341848a8:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341848aa:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341848ae:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341848b0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341848b4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341848b8:	3f01      	subs	r7, #1
341848ba:	4305      	orrs	r5, r0
341848bc:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341848c0:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
341848c4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341848c8:	f7ff b917 	b.w	34183afa <HAL_RCCEx_PeriphCLKConfig+0x55e>
341848cc:	f04f 0c04 	mov.w	ip, #4
341848d0:	4e5d      	ldr	r6, [pc, #372]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341848d2:	69e7      	ldr	r7, [r4, #28]
341848d4:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
341848d8:	69a0      	ldr	r0, [r4, #24]
341848da:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341848de:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341848e2:	3f01      	subs	r7, #1
341848e4:	4305      	orrs	r5, r0
341848e6:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341848ea:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
341848ee:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341848f2:	f7fe beb4 	b.w	3418365e <HAL_RCCEx_PeriphCLKConfig+0xc2>
341848f6:	f04f 0c04 	mov.w	ip, #4
341848fa:	4e53      	ldr	r6, [pc, #332]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341848fc:	69e7      	ldr	r7, [r4, #28]
341848fe:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34184902:	69a0      	ldr	r0, [r4, #24]
34184904:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184908:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418490c:	3f01      	subs	r7, #1
3418490e:	4305      	orrs	r5, r0
34184910:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184914:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34184918:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418491c:	f7fe bec0 	b.w	341836a0 <HAL_RCCEx_PeriphCLKConfig+0x104>
34184920:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184924:	4d48      	ldr	r5, [pc, #288]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184926:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184928:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418492c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418492e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184932:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184936:	3e01      	subs	r6, #1
34184938:	4301      	orrs	r1, r0
3418493a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418493e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184942:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184946:	e4a8      	b.n	3418429a <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34184948:	f44f 7c00 	mov.w	ip, #512	@ 0x200
3418494c:	4e3e      	ldr	r6, [pc, #248]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418494e:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184950:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184954:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184956:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418495a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418495e:	3f01      	subs	r7, #1
34184960:	4305      	orrs	r5, r0
34184962:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184966:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
3418496a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418496e:	f7ff b8a3 	b.w	34183ab8 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34184972:	f04f 0c08 	mov.w	ip, #8
34184976:	4e34      	ldr	r6, [pc, #208]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184978:	6a67      	ldr	r7, [r4, #36]	@ 0x24
3418497a:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
3418497e:	6a20      	ldr	r0, [r4, #32]
34184980:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184984:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184988:	3f01      	subs	r7, #1
3418498a:	4305      	orrs	r5, r0
3418498c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184990:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184994:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184998:	f7fe bed9 	b.w	3418374e <HAL_RCCEx_PeriphCLKConfig+0x1b2>
3418499c:	f04f 0c04 	mov.w	ip, #4
341849a0:	4e29      	ldr	r6, [pc, #164]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341849a2:	69e7      	ldr	r7, [r4, #28]
341849a4:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
341849a8:	69a0      	ldr	r0, [r4, #24]
341849aa:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341849ae:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341849b2:	3f01      	subs	r7, #1
341849b4:	4305      	orrs	r5, r0
341849b6:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341849ba:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
341849be:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849c2:	f7fe be8e 	b.w	341836e2 <HAL_RCCEx_PeriphCLKConfig+0x146>
341849c6:	f44f 6c00 	mov.w	ip, #2048	@ 0x800
341849ca:	4e1f      	ldr	r6, [pc, #124]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341849cc:	6e67      	ldr	r7, [r4, #100]	@ 0x64
341849ce:	f8d6 10f0 	ldr.w	r1, [r6, #240]	@ 0xf0
341849d2:	6e20      	ldr	r0, [r4, #96]	@ 0x60
341849d4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341849d8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341849dc:	3f01      	subs	r7, #1
341849de:	4301      	orrs	r1, r0
341849e0:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341849e4:	f8c6 10f0 	str.w	r1, [r6, #240]	@ 0xf0
341849e8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849ec:	f7fe bf51 	b.w	34183892 <HAL_RCCEx_PeriphCLKConfig+0x2f6>
341849f0:	f44f 3c80 	mov.w	ip, #65536	@ 0x10000
341849f4:	4e14      	ldr	r6, [pc, #80]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341849f6:	f8d4 708c 	ldr.w	r7, [r4, #140]	@ 0x8c
341849fa:	f8d6 1104 	ldr.w	r1, [r6, #260]	@ 0x104
341849fe:	f8d4 0088 	ldr.w	r0, [r4, #136]	@ 0x88
34184a02:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a06:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a0a:	3f01      	subs	r7, #1
34184a0c:	4301      	orrs	r1, r0
34184a0e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184a12:	f8c6 1104 	str.w	r1, [r6, #260]	@ 0x104
34184a16:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a1a:	f7fe bf23 	b.w	34183864 <HAL_RCCEx_PeriphCLKConfig+0x2c8>
34184a1e:	f44f 5c80 	mov.w	ip, #4096	@ 0x1000
34184a22:	4d09      	ldr	r5, [pc, #36]	@ (34184a48 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184a24:	6ee7      	ldr	r7, [r4, #108]	@ 0x6c
34184a26:	f8d5 10f4 	ldr.w	r1, [r5, #244]	@ 0xf4
34184a2a:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
34184a2c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a30:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a34:	3f01      	subs	r7, #1
34184a36:	4301      	orrs	r1, r0
34184a38:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184a3c:	f8c5 10f4 	str.w	r1, [r5, #244]	@ 0xf4
34184a40:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34184a44:	f7fe bf82 	b.w	3418394c <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34184a48:	56028000 	.word	0x56028000
34184a4c:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184a50:	4edc      	ldr	r6, [pc, #880]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184a52:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184a54:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184a58:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184a5a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a5e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a62:	3f01      	subs	r7, #1
34184a64:	4305      	orrs	r5, r0
34184a66:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a6a:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184a6e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a72:	f7ff b862 	b.w	34183b3a <HAL_RCCEx_PeriphCLKConfig+0x59e>
34184a76:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184a7a:	4ed2      	ldr	r6, [pc, #840]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184a7c:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184a7e:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184a82:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184a84:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a88:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a8c:	3f01      	subs	r7, #1
34184a8e:	4305      	orrs	r5, r0
34184a90:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a94:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184a98:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a9c:	f7fe bf88 	b.w	341839b0 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184aa0:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184aa4:	4ec7      	ldr	r6, [pc, #796]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184aa6:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184aa8:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184aac:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184aae:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184ab2:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184ab6:	3f01      	subs	r7, #1
34184ab8:	4305      	orrs	r5, r0
34184aba:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184abe:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184ac2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184ac6:	f7fe bfb5 	b.w	34183a34 <HAL_RCCEx_PeriphCLKConfig+0x498>
34184aca:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184ace:	4ebd      	ldr	r6, [pc, #756]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184ad0:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184ad2:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184ad6:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184ad8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184adc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184ae0:	3f01      	subs	r7, #1
34184ae2:	4305      	orrs	r5, r0
34184ae4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184ae8:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184aec:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184af0:	f7ff b863 	b.w	34183bba <HAL_RCCEx_PeriphCLKConfig+0x61e>
34184af4:	f44f 4c00 	mov.w	ip, #32768	@ 0x8000
34184af8:	4eb2      	ldr	r6, [pc, #712]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184afa:	f8d4 7084 	ldr.w	r7, [r4, #132]	@ 0x84
34184afe:	f8d6 1100 	ldr.w	r1, [r6, #256]	@ 0x100
34184b02:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
34184b06:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b0a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b0e:	3f01      	subs	r7, #1
34184b10:	4301      	orrs	r1, r0
34184b12:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184b16:	f8c6 1100 	str.w	r1, [r6, #256]	@ 0x100
34184b1a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b1e:	f7ff b900 	b.w	34183d22 <HAL_RCCEx_PeriphCLKConfig+0x786>
34184b22:	2740      	movs	r7, #64	@ 0x40
34184b24:	4da7      	ldr	r5, [pc, #668]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184b26:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
34184b28:	f8d5 10dc 	ldr.w	r1, [r5, #220]	@ 0xdc
34184b2c:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184b2e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b32:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b36:	3e01      	subs	r6, #1
34184b38:	4301      	orrs	r1, r0
34184b3a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184b3e:	f8c5 10dc 	str.w	r1, [r5, #220]	@ 0xdc
34184b42:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184b46:	f7ff b955 	b.w	34183df4 <HAL_RCCEx_PeriphCLKConfig+0x858>
34184b4a:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184b4e:	4e9d      	ldr	r6, [pc, #628]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184b50:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184b52:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184b56:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184b58:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b5c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b60:	3f01      	subs	r7, #1
34184b62:	4305      	orrs	r5, r0
34184b64:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b68:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184b6c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b70:	f7fe bf81 	b.w	34183a76 <HAL_RCCEx_PeriphCLKConfig+0x4da>
34184b74:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184b78:	4e92      	ldr	r6, [pc, #584]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184b7a:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184b7c:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184b80:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184b82:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b86:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b8a:	3f01      	subs	r7, #1
34184b8c:	4301      	orrs	r1, r0
34184b8e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184b92:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184b96:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b9a:	f7fe be34 	b.w	34183806 <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184b9e:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184ba2:	4e88      	ldr	r6, [pc, #544]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184ba4:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184ba6:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184baa:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184bac:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184bb0:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184bb4:	3f01      	subs	r7, #1
34184bb6:	4305      	orrs	r5, r0
34184bb8:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184bbc:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184bc0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184bc4:	f7fe bfd9 	b.w	34183b7a <HAL_RCCEx_PeriphCLKConfig+0x5de>
34184bc8:	f04f 0c04 	mov.w	ip, #4
34184bcc:	4e7d      	ldr	r6, [pc, #500]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184bce:	69e7      	ldr	r7, [r4, #28]
34184bd0:	f8d6 10cc 	ldr.w	r1, [r6, #204]	@ 0xcc
34184bd4:	69a0      	ldr	r0, [r4, #24]
34184bd6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184bda:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184bde:	3f01      	subs	r7, #1
34184be0:	4301      	orrs	r1, r0
34184be2:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184be6:	f8c6 10cc 	str.w	r1, [r6, #204]	@ 0xcc
34184bea:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184bee:	f7fe bd96 	b.w	3418371e <HAL_RCCEx_PeriphCLKConfig+0x182>
34184bf2:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
34184bf6:	4e73      	ldr	r6, [pc, #460]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184bf8:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
34184bfc:	f8d6 110c 	ldr.w	r1, [r6, #268]	@ 0x10c
34184c00:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
34184c04:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c08:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c0c:	3f01      	subs	r7, #1
34184c0e:	4301      	orrs	r1, r0
34184c10:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184c14:	f8c6 110c 	str.w	r1, [r6, #268]	@ 0x10c
34184c18:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c1c:	f7fe beb0 	b.w	34183980 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34184c20:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184c24:	4e67      	ldr	r6, [pc, #412]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184c26:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184c28:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184c2c:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184c2e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c32:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c36:	3f01      	subs	r7, #1
34184c38:	4301      	orrs	r1, r0
34184c3a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184c3e:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184c42:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c46:	f7fe bdc1 	b.w	341837cc <HAL_RCCEx_PeriphCLKConfig+0x230>
34184c4a:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184c4e:	4e5d      	ldr	r6, [pc, #372]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184c50:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184c52:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184c56:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184c58:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184c5c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184c60:	3f01      	subs	r7, #1
34184c62:	4305      	orrs	r5, r0
34184c64:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184c68:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184c6c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c70:	f7fe bebf 	b.w	341839f2 <HAL_RCCEx_PeriphCLKConfig+0x456>
34184c74:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184c78:	4d52      	ldr	r5, [pc, #328]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184c7a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184c7c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184c80:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184c82:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c86:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c8a:	3e01      	subs	r6, #1
34184c8c:	4301      	orrs	r1, r0
34184c8e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184c92:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184c96:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184c9a:	f7ff badb 	b.w	34184254 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34184c9e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184ca2:	4d48      	ldr	r5, [pc, #288]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184ca4:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184ca6:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184caa:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184cac:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184cb0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184cb4:	3e01      	subs	r6, #1
34184cb6:	4301      	orrs	r1, r0
34184cb8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184cbc:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184cc0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184cc4:	f7ff ba3a 	b.w	3418413c <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184cc8:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184ccc:	4d3d      	ldr	r5, [pc, #244]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184cce:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184cd0:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184cd4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184cd6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184cda:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184cde:	3e01      	subs	r6, #1
34184ce0:	4301      	orrs	r1, r0
34184ce2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184ce6:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184cea:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184cee:	f7ff baf7 	b.w	341842e0 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34184cf2:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
34184cf6:	4d33      	ldr	r5, [pc, #204]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184cf8:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
34184cfa:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34184cfe:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184d00:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d04:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d08:	3e01      	subs	r6, #1
34184d0a:	4301      	orrs	r1, r0
34184d0c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184d10:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34184d14:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184d18:	f7ff bb4e 	b.w	341843b8 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
34184d1c:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
34184d20:	4d28      	ldr	r5, [pc, #160]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184d22:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
34184d24:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34184d28:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184d2a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d2e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d32:	3e01      	subs	r6, #1
34184d34:	4301      	orrs	r1, r0
34184d36:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184d3a:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34184d3e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184d42:	f7ff bb67 	b.w	34184414 <HAL_RCCEx_PeriphCLKConfig+0xe78>
34184d46:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184d4a:	4d1e      	ldr	r5, [pc, #120]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184d4c:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184d4e:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184d52:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184d54:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d58:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d5c:	3e01      	subs	r6, #1
34184d5e:	4301      	orrs	r1, r0
34184d60:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184d64:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184d68:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184d6c:	f7ff b8e3 	b.w	34183f36 <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184d70:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184d74:	4e13      	ldr	r6, [pc, #76]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184d76:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184d78:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184d7c:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184d7e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d82:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d86:	3f01      	subs	r7, #1
34184d88:	4301      	orrs	r1, r0
34184d8a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184d8e:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184d92:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184d96:	f7fe bfdc 	b.w	34183d52 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34184d9a:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184d9e:	4e09      	ldr	r6, [pc, #36]	@ (34184dc4 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184da0:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184da2:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184da6:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184da8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184dac:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184db0:	3f01      	subs	r7, #1
34184db2:	4305      	orrs	r5, r0
34184db4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184db8:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184dbc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184dc0:	f7fe bf77 	b.w	34183cb2 <HAL_RCCEx_PeriphCLKConfig+0x716>
34184dc4:	56028000 	.word	0x56028000
34184dc8:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34184dcc:	4eda      	ldr	r6, [pc, #872]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184dce:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
34184dd2:	f8d6 1110 	ldr.w	r1, [r6, #272]	@ 0x110
34184dd6:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
34184dda:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184dde:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184de2:	3f01      	subs	r7, #1
34184de4:	4301      	orrs	r1, r0
34184de6:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184dea:	f8c6 1110 	str.w	r1, [r6, #272]	@ 0x110
34184dee:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184df2:	f7fe bfc3 	b.w	34183d7c <HAL_RCCEx_PeriphCLKConfig+0x7e0>
34184df6:	2780      	movs	r7, #128	@ 0x80
34184df8:	4dcf      	ldr	r5, [pc, #828]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184dfa:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184dfc:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184e00:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184e02:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e06:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e0a:	3e01      	subs	r6, #1
34184e0c:	4301      	orrs	r1, r0
34184e0e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184e12:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184e16:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184e1a:	f7ff b823 	b.w	34183e64 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34184e1e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184e22:	4dc5      	ldr	r5, [pc, #788]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184e24:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184e26:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184e2a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184e2c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e30:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e34:	3e01      	subs	r6, #1
34184e36:	4301      	orrs	r1, r0
34184e38:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184e3c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184e40:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184e44:	f7ff b9e3 	b.w	3418420e <HAL_RCCEx_PeriphCLKConfig+0xc72>
34184e48:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184e4c:	4dba      	ldr	r5, [pc, #744]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184e4e:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184e50:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184e54:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184e56:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e5a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e5e:	3e01      	subs	r6, #1
34184e60:	4301      	orrs	r1, r0
34184e62:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184e66:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184e6a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184e6e:	f7ff b942 	b.w	341840f6 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184e72:	f44f 7c80 	mov.w	ip, #256	@ 0x100
34184e76:	4eb0      	ldr	r6, [pc, #704]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184e78:	6ce7      	ldr	r7, [r4, #76]	@ 0x4c
34184e7a:	f8d6 10e4 	ldr.w	r1, [r6, #228]	@ 0xe4
34184e7e:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184e80:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e84:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e88:	3f01      	subs	r7, #1
34184e8a:	4301      	orrs	r1, r0
34184e8c:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184e90:	f8c6 10e4 	str.w	r1, [r6, #228]	@ 0xe4
34184e94:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184e98:	f7fe bf2c 	b.w	34183cf4 <HAL_RCCEx_PeriphCLKConfig+0x758>
34184e9c:	2780      	movs	r7, #128	@ 0x80
34184e9e:	4da6      	ldr	r5, [pc, #664]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184ea0:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184ea2:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184ea6:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184ea8:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184eac:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184eb0:	3e01      	subs	r6, #1
34184eb2:	4301      	orrs	r1, r0
34184eb4:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184eb8:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184ebc:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184ec0:	f7fe bff3 	b.w	34183eaa <HAL_RCCEx_PeriphCLKConfig+0x90e>
34184ec4:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184ec8:	4d9b      	ldr	r5, [pc, #620]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184eca:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184ecc:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184ed0:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184ed2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ed6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184eda:	3e01      	subs	r6, #1
34184edc:	4301      	orrs	r1, r0
34184ede:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184ee2:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184ee6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184eea:	f7ff b8be 	b.w	3418406a <HAL_RCCEx_PeriphCLKConfig+0xace>
34184eee:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184ef2:	4d91      	ldr	r5, [pc, #580]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184ef4:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184ef6:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184efa:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184efc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f00:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f04:	3e01      	subs	r6, #1
34184f06:	4301      	orrs	r1, r0
34184f08:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184f0c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184f10:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f14:	f7ff b935 	b.w	34184182 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34184f18:	2780      	movs	r7, #128	@ 0x80
34184f1a:	4d87      	ldr	r5, [pc, #540]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f1c:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184f1e:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184f22:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184f24:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f28:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f2c:	3e01      	subs	r6, #1
34184f2e:	4301      	orrs	r1, r0
34184f30:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184f34:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184f38:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f3c:	f7ff b872 	b.w	34184024 <HAL_RCCEx_PeriphCLKConfig+0xa88>
34184f40:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184f44:	4e7c      	ldr	r6, [pc, #496]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f46:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184f48:	f8d6 50dc 	ldr.w	r5, [r6, #220]	@ 0xdc
34184f4c:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184f4e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184f52:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184f56:	3f01      	subs	r7, #1
34184f58:	4305      	orrs	r5, r0
34184f5a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184f5e:	f8c6 50dc 	str.w	r5, [r6, #220]	@ 0xdc
34184f62:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184f66:	f7fe bf21 	b.w	34183dac <HAL_RCCEx_PeriphCLKConfig+0x810>
34184f6a:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184f6e:	4d72      	ldr	r5, [pc, #456]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f70:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184f72:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184f76:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184f78:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f7c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f80:	3e01      	subs	r6, #1
34184f82:	4301      	orrs	r1, r0
34184f84:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184f88:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184f8c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f90:	f7ff b848 	b.w	34184024 <HAL_RCCEx_PeriphCLKConfig+0xa88>
34184f94:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184f98:	4d67      	ldr	r5, [pc, #412]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f9a:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184f9c:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184fa0:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184fa2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184fa6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184faa:	3e01      	subs	r6, #1
34184fac:	4301      	orrs	r1, r0
34184fae:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184fb2:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184fb6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184fba:	f7ff b856 	b.w	3418406a <HAL_RCCEx_PeriphCLKConfig+0xace>
34184fbe:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184fc2:	4d5d      	ldr	r5, [pc, #372]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184fc4:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184fc6:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184fca:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184fcc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184fd0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184fd4:	3e01      	subs	r6, #1
34184fd6:	4301      	orrs	r1, r0
34184fd8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184fdc:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184fe0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184fe4:	f7ff b887 	b.w	341840f6 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184fe8:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184fec:	4d52      	ldr	r5, [pc, #328]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184fee:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184ff0:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184ff4:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184ff6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ffa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ffe:	3e01      	subs	r6, #1
34185000:	4301      	orrs	r1, r0
34185002:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185006:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418500a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418500e:	f7ff b8b8 	b.w	34184182 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34185012:	2780      	movs	r7, #128	@ 0x80
34185014:	4d48      	ldr	r5, [pc, #288]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34185016:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34185018:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
3418501c:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418501e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185022:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185026:	3e01      	subs	r6, #1
34185028:	4301      	orrs	r1, r0
3418502a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418502e:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34185032:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185036:	f7fe bedd 	b.w	34183df4 <HAL_RCCEx_PeriphCLKConfig+0x858>
3418503a:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418503e:	4e3e      	ldr	r6, [pc, #248]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34185040:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34185042:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34185046:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34185048:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418504c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185050:	3f01      	subs	r7, #1
34185052:	4305      	orrs	r5, r0
34185054:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185058:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418505c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185060:	f7fe bd09 	b.w	34183a76 <HAL_RCCEx_PeriphCLKConfig+0x4da>
34185064:	f04f 0c08 	mov.w	ip, #8
34185068:	4e33      	ldr	r6, [pc, #204]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418506a:	6a67      	ldr	r7, [r4, #36]	@ 0x24
3418506c:	f8d6 10d0 	ldr.w	r1, [r6, #208]	@ 0xd0
34185070:	6a20      	ldr	r0, [r4, #32]
34185072:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185076:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418507a:	3f01      	subs	r7, #1
3418507c:	4301      	orrs	r1, r0
3418507e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34185082:	f8c6 10d0 	str.w	r1, [r6, #208]	@ 0xd0
34185086:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418508a:	f7fe bb48 	b.w	3418371e <HAL_RCCEx_PeriphCLKConfig+0x182>
3418508e:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34185092:	4e29      	ldr	r6, [pc, #164]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34185094:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34185096:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
3418509a:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418509c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341850a0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341850a4:	3f01      	subs	r7, #1
341850a6:	4301      	orrs	r1, r0
341850a8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341850ac:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
341850b0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341850b4:	f7fe bba7 	b.w	34183806 <HAL_RCCEx_PeriphCLKConfig+0x26a>
341850b8:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341850bc:	4d1e      	ldr	r5, [pc, #120]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341850be:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341850c0:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341850c4:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341850c6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341850ca:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341850ce:	3e01      	subs	r6, #1
341850d0:	4301      	orrs	r1, r0
341850d2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341850d6:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341850da:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341850de:	f7ff b8b9 	b.w	34184254 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
341850e2:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341850e6:	4d14      	ldr	r5, [pc, #80]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341850e8:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341850ea:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341850ee:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341850f0:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341850f4:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341850f8:	3e01      	subs	r6, #1
341850fa:	4301      	orrs	r1, r0
341850fc:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185100:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185104:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185108:	f7ff b8c7 	b.w	3418429a <HAL_RCCEx_PeriphCLKConfig+0xcfe>
3418510c:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34185110:	4e09      	ldr	r6, [pc, #36]	@ (34185138 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34185112:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34185114:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34185118:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418511a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418511e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185122:	3f01      	subs	r7, #1
34185124:	4301      	orrs	r1, r0
34185126:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418512a:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
3418512e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185132:	f7fe bb4b 	b.w	341837cc <HAL_RCCEx_PeriphCLKConfig+0x230>
34185136:	bf00      	nop
34185138:	56028000 	.word	0x56028000
3418513c:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34185140:	4eda      	ldr	r6, [pc, #872]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185142:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34185144:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34185148:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418514a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418514e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185152:	3f01      	subs	r7, #1
34185154:	4305      	orrs	r5, r0
34185156:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418515a:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418515e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185162:	f7fe bc46 	b.w	341839f2 <HAL_RCCEx_PeriphCLKConfig+0x456>
34185166:	f04f 0c80 	mov.w	ip, #128	@ 0x80
3418516a:	4ed0      	ldr	r6, [pc, #832]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418516c:	6c67      	ldr	r7, [r4, #68]	@ 0x44
3418516e:	f8d6 50e0 	ldr.w	r5, [r6, #224]	@ 0xe0
34185172:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34185174:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185178:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418517c:	3f01      	subs	r7, #1
3418517e:	4305      	orrs	r5, r0
34185180:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185184:	f8c6 50e0 	str.w	r5, [r6, #224]	@ 0xe0
34185188:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418518c:	f7fe be0e 	b.w	34183dac <HAL_RCCEx_PeriphCLKConfig+0x810>
34185190:	f44f 7780 	mov.w	r7, #256	@ 0x100
34185194:	4dc5      	ldr	r5, [pc, #788]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185196:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34185198:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418519c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418519e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341851a2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341851a6:	3e01      	subs	r6, #1
341851a8:	4301      	orrs	r1, r0
341851aa:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341851ae:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341851b2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341851b6:	f7fe be78 	b.w	34183eaa <HAL_RCCEx_PeriphCLKConfig+0x90e>
341851ba:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341851be:	4dbb      	ldr	r5, [pc, #748]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341851c0:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341851c2:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341851c6:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341851c8:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341851cc:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341851d0:	3e01      	subs	r6, #1
341851d2:	4301      	orrs	r1, r0
341851d4:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341851d8:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341851dc:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341851e0:	f7ff b815 	b.w	3418420e <HAL_RCCEx_PeriphCLKConfig+0xc72>
341851e4:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341851e8:	4db0      	ldr	r5, [pc, #704]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341851ea:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341851ec:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341851f0:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341851f2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341851f6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341851fa:	3e01      	subs	r6, #1
341851fc:	4301      	orrs	r1, r0
341851fe:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185202:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185206:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418520a:	f7fe bf51 	b.w	341840b0 <HAL_RCCEx_PeriphCLKConfig+0xb14>
3418520e:	f44f 5c00 	mov.w	ip, #8192	@ 0x2000
34185212:	4ea6      	ldr	r6, [pc, #664]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185214:	6f67      	ldr	r7, [r4, #116]	@ 0x74
34185216:	f8d6 10f8 	ldr.w	r1, [r6, #248]	@ 0xf8
3418521a:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418521c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185220:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185224:	3f01      	subs	r7, #1
34185226:	4301      	orrs	r1, r0
34185228:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418522c:	f8c6 10f8 	str.w	r1, [r6, #248]	@ 0xf8
34185230:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185234:	f7fe bd5e 	b.w	34183cf4 <HAL_RCCEx_PeriphCLKConfig+0x758>
34185238:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418523c:	4d9b      	ldr	r5, [pc, #620]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418523e:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34185240:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34185244:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34185246:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418524a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418524e:	3e01      	subs	r6, #1
34185250:	4301      	orrs	r1, r0
34185252:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185256:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418525a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418525e:	f7fe be01 	b.w	34183e64 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34185262:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185266:	4d91      	ldr	r5, [pc, #580]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185268:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418526a:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418526e:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185270:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185274:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185278:	3e01      	subs	r6, #1
3418527a:	4301      	orrs	r1, r0
3418527c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185280:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185284:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185288:	f7ff b82a 	b.w	341842e0 <HAL_RCCEx_PeriphCLKConfig+0xd44>
3418528c:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185290:	4d86      	ldr	r5, [pc, #536]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185292:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185294:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185298:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418529a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418529e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341852a2:	3e01      	subs	r6, #1
341852a4:	4301      	orrs	r1, r0
341852a6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341852aa:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341852ae:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341852b2:	f7fe be40 	b.w	34183f36 <HAL_RCCEx_PeriphCLKConfig+0x99a>
341852b6:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341852ba:	4e7c      	ldr	r6, [pc, #496]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341852bc:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341852be:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341852c2:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341852c4:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341852c8:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341852cc:	3f01      	subs	r7, #1
341852ce:	4305      	orrs	r5, r0
341852d0:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341852d4:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341852d8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341852dc:	f7fe bb68 	b.w	341839b0 <HAL_RCCEx_PeriphCLKConfig+0x414>
341852e0:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341852e4:	4e71      	ldr	r6, [pc, #452]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341852e6:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341852e8:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341852ec:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341852ee:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341852f2:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341852f6:	3f01      	subs	r7, #1
341852f8:	4305      	orrs	r5, r0
341852fa:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341852fe:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34185302:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185306:	f7fe bb95 	b.w	34183a34 <HAL_RCCEx_PeriphCLKConfig+0x498>
3418530a:	f04f 0c10 	mov.w	ip, #16
3418530e:	4e67      	ldr	r6, [pc, #412]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185310:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34185312:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
34185316:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34185318:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418531c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185320:	3f01      	subs	r7, #1
34185322:	4305      	orrs	r5, r0
34185324:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185328:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
3418532c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185330:	f7fe ba0d 	b.w	3418374e <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34185334:	f04f 0c08 	mov.w	ip, #8
34185338:	4e5c      	ldr	r6, [pc, #368]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418533a:	6a67      	ldr	r7, [r4, #36]	@ 0x24
3418533c:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34185340:	6a20      	ldr	r0, [r4, #32]
34185342:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185346:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418534a:	3f01      	subs	r7, #1
3418534c:	4305      	orrs	r5, r0
3418534e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185352:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34185356:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418535a:	f7fe b9c2 	b.w	341836e2 <HAL_RCCEx_PeriphCLKConfig+0x146>
3418535e:	f04f 0c08 	mov.w	ip, #8
34185362:	4e52      	ldr	r6, [pc, #328]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185364:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34185366:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
3418536a:	6a20      	ldr	r0, [r4, #32]
3418536c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185370:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185374:	3f01      	subs	r7, #1
34185376:	4305      	orrs	r5, r0
34185378:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418537c:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34185380:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185384:	f7fe b96b 	b.w	3418365e <HAL_RCCEx_PeriphCLKConfig+0xc2>
34185388:	f04f 0c08 	mov.w	ip, #8
3418538c:	4e47      	ldr	r6, [pc, #284]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418538e:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34185390:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34185394:	6a20      	ldr	r0, [r4, #32]
34185396:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418539a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418539e:	3f01      	subs	r7, #1
341853a0:	4305      	orrs	r5, r0
341853a2:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341853a6:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
341853aa:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341853ae:	f7fe b977 	b.w	341836a0 <HAL_RCCEx_PeriphCLKConfig+0x104>
341853b2:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341853b6:	4e3d      	ldr	r6, [pc, #244]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341853b8:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341853ba:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341853be:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341853c0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341853c4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341853c8:	3f01      	subs	r7, #1
341853ca:	4305      	orrs	r5, r0
341853cc:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341853d0:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341853d4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341853d8:	f7fe bb6e 	b.w	34183ab8 <HAL_RCCEx_PeriphCLKConfig+0x51c>
341853dc:	f04f 0c80 	mov.w	ip, #128	@ 0x80
341853e0:	4e32      	ldr	r6, [pc, #200]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341853e2:	6c67      	ldr	r7, [r4, #68]	@ 0x44
341853e4:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
341853e8:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341853ea:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341853ee:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341853f2:	3f01      	subs	r7, #1
341853f4:	4301      	orrs	r1, r0
341853f6:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341853fa:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
341853fe:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185402:	f7fe bca6 	b.w	34183d52 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34185406:	2780      	movs	r7, #128	@ 0x80
34185408:	4d28      	ldr	r5, [pc, #160]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418540a:	6c66      	ldr	r6, [r4, #68]	@ 0x44
3418540c:	f8d5 30e0 	ldr.w	r3, [r5, #224]	@ 0xe0
34185410:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34185412:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
34185416:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
3418541a:	3e01      	subs	r6, #1
3418541c:	4303      	orrs	r3, r0
3418541e:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
34185422:	f8c5 30e0 	str.w	r3, [r5, #224]	@ 0xe0
34185426:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418542a:	f7fe bd03 	b.w	34183e34 <HAL_RCCEx_PeriphCLKConfig+0x898>
3418542e:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185432:	4d1e      	ldr	r5, [pc, #120]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185434:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185436:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418543a:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418543c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185440:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185444:	3e01      	subs	r6, #1
34185446:	4301      	orrs	r1, r0
34185448:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418544c:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185450:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185454:	f7fe be72 	b.w	3418413c <HAL_RCCEx_PeriphCLKConfig+0xba0>
34185458:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418545c:	4d13      	ldr	r5, [pc, #76]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418545e:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185460:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185464:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185466:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418546a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418546e:	3e01      	subs	r6, #1
34185470:	4301      	orrs	r1, r0
34185472:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185476:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418547a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418547e:	f7fe bea3 	b.w	341841c8 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34185482:	f04f 0c10 	mov.w	ip, #16
34185486:	4e09      	ldr	r6, [pc, #36]	@ (341854ac <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185488:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
3418548a:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
3418548e:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34185490:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185494:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185498:	3f01      	subs	r7, #1
3418549a:	4305      	orrs	r5, r0
3418549c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341854a0:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
341854a4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341854a8:	f7fe b972 	b.w	34183790 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
341854ac:	56028000 	.word	0x56028000
341854b0:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341854b4:	4e2b      	ldr	r6, [pc, #172]	@ (34185564 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
341854b6:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341854b8:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341854bc:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341854be:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341854c2:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341854c6:	3f01      	subs	r7, #1
341854c8:	4305      	orrs	r5, r0
341854ca:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341854ce:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341854d2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341854d6:	f7fe bb10 	b.w	34183afa <HAL_RCCEx_PeriphCLKConfig+0x55e>
341854da:	f44f 7780 	mov.w	r7, #256	@ 0x100
341854de:	4d21      	ldr	r5, [pc, #132]	@ (34185564 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
341854e0:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341854e2:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341854e6:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341854e8:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341854ec:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341854f0:	3e01      	subs	r6, #1
341854f2:	4301      	orrs	r1, r0
341854f4:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341854f8:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341854fc:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185500:	f7fe bcf6 	b.w	34183ef0 <HAL_RCCEx_PeriphCLKConfig+0x954>
34185504:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185508:	4d16      	ldr	r5, [pc, #88]	@ (34185564 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
3418550a:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418550c:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185510:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185512:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185516:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418551a:	3e01      	subs	r6, #1
3418551c:	4301      	orrs	r1, r0
3418551e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185522:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185526:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418552a:	f7fe bd27 	b.w	34183f7c <HAL_RCCEx_PeriphCLKConfig+0x9e0>
3418552e:	f7fc fd33 	bl	34181f98 <HAL_GetTick>
34185532:	4605      	mov	r5, r0
34185534:	4e0b      	ldr	r6, [pc, #44]	@ (34185564 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34185536:	6873      	ldr	r3, [r6, #4]
34185538:	0798      	lsls	r0, r3, #30
3418553a:	d505      	bpl.n	34185548 <HAL_RCCEx_PeriphCLKConfig+0x1fac>
3418553c:	e9d4 3200 	ldrd	r3, r2, [r4]
34185540:	f8d4 0188 	ldr.w	r0, [r4, #392]	@ 0x188
34185544:	f7fe b840 	b.w	341835c8 <HAL_RCCEx_PeriphCLKConfig+0x2c>
34185548:	f7fc fd26 	bl	34181f98 <HAL_GetTick>
3418554c:	f241 3388 	movw	r3, #5000	@ 0x1388
34185550:	1b40      	subs	r0, r0, r5
34185552:	4298      	cmp	r0, r3
34185554:	d9ef      	bls.n	34185536 <HAL_RCCEx_PeriphCLKConfig+0x1f9a>
34185556:	f04f 0801 	mov.w	r8, #1
3418555a:	e9d4 3200 	ldrd	r3, r2, [r4]
3418555e:	f7fe b843 	b.w	341835e8 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34185562:	bf00      	nop
34185564:	56028000 	.word	0x56028000

34185568 <HAL_RCCEx_GetPLL1CLKFreq>:
34185568:	4a55      	ldr	r2, [pc, #340]	@ (341856c0 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
3418556a:	6853      	ldr	r3, [r2, #4]
3418556c:	f413 7380 	ands.w	r3, r3, #256	@ 0x100
34185570:	d019      	beq.n	341855a6 <HAL_RCCEx_GetPLL1CLKFreq+0x3e>
34185572:	f8d2 0088 	ldr.w	r0, [r2, #136]	@ 0x88
34185576:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
3418557a:	d02d      	beq.n	341855d8 <HAL_RCCEx_GetPLL1CLKFreq+0x70>
3418557c:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34185580:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185584:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185588:	d02d      	beq.n	341855e6 <HAL_RCCEx_GetPLL1CLKFreq+0x7e>
3418558a:	d837      	bhi.n	341855fc <HAL_RCCEx_GetPLL1CLKFreq+0x94>
3418558c:	2b00      	cmp	r3, #0
3418558e:	f000 8085 	beq.w	3418569c <HAL_RCCEx_GetPLL1CLKFreq+0x134>
34185592:	6850      	ldr	r0, [r2, #4]
34185594:	f010 0004 	ands.w	r0, r0, #4
34185598:	d024      	beq.n	341855e4 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
3418559a:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418559c:	059a      	lsls	r2, r3, #22
3418559e:	f140 808c 	bpl.w	341856ba <HAL_RCCEx_GetPLL1CLKFreq+0x152>
341855a2:	4948      	ldr	r1, [pc, #288]	@ (341856c4 <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
341855a4:	e02e      	b.n	34185604 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
341855a6:	f8d2 0080 	ldr.w	r0, [r2, #128]	@ 0x80
341855aa:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
341855ae:	d012      	beq.n	341855d6 <HAL_RCCEx_GetPLL1CLKFreq+0x6e>
341855b0:	f8d2 1080 	ldr.w	r1, [r2, #128]	@ 0x80
341855b4:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
341855b8:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341855bc:	d00d      	beq.n	341855da <HAL_RCCEx_GetPLL1CLKFreq+0x72>
341855be:	d818      	bhi.n	341855f2 <HAL_RCCEx_GetPLL1CLKFreq+0x8a>
341855c0:	2900      	cmp	r1, #0
341855c2:	d061      	beq.n	34185688 <HAL_RCCEx_GetPLL1CLKFreq+0x120>
341855c4:	6850      	ldr	r0, [r2, #4]
341855c6:	f010 0004 	ands.w	r0, r0, #4
341855ca:	d00b      	beq.n	341855e4 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
341855cc:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341855ce:	059b      	lsls	r3, r3, #22
341855d0:	d471      	bmi.n	341856b6 <HAL_RCCEx_GetPLL1CLKFreq+0x14e>
341855d2:	483d      	ldr	r0, [pc, #244]	@ (341856c8 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
341855d4:	4770      	bx	lr
341855d6:	4770      	bx	lr
341855d8:	4770      	bx	lr
341855da:	6850      	ldr	r0, [r2, #4]
341855dc:	f010 0010 	ands.w	r0, r0, #16
341855e0:	d068      	beq.n	341856b4 <HAL_RCCEx_GetPLL1CLKFreq+0x14c>
341855e2:	483a      	ldr	r0, [pc, #232]	@ (341856cc <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
341855e4:	4770      	bx	lr
341855e6:	6850      	ldr	r0, [r2, #4]
341855e8:	f010 0010 	ands.w	r0, r0, #16
341855ec:	d0fa      	beq.n	341855e4 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
341855ee:	4937      	ldr	r1, [pc, #220]	@ (341856cc <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
341855f0:	e008      	b.n	34185604 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
341855f2:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341855f6:	d15b      	bne.n	341856b0 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
341855f8:	4835      	ldr	r0, [pc, #212]	@ (341856d0 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
341855fa:	4770      	bx	lr
341855fc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185600:	d156      	bne.n	341856b0 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
34185602:	4933      	ldr	r1, [pc, #204]	@ (341856d0 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
34185604:	4b2e      	ldr	r3, [pc, #184]	@ (341856c0 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
34185606:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
3418560a:	f3c2 5c05 	ubfx	ip, r2, #20, #6
3418560e:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34185612:	4660      	mov	r0, ip
34185614:	d0e6      	beq.n	341855e4 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34185616:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
3418561a:	f8d3 0084 	ldr.w	r0, [r3, #132]	@ 0x84
3418561e:	f3c2 220b 	ubfx	r2, r2, #8, #12
34185622:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34185626:	ee07 0a10 	vmov	s14, r0
3418562a:	ee07 2a90 	vmov	s15, r2
3418562e:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34185632:	eddf 4a28 	vldr	s9, [pc, #160]	@ 341856d4 <HAL_RCCEx_GetPLL1CLKFreq+0x16c>
34185636:	ee07 1a10 	vmov	s14, r1
3418563a:	eef8 7ae7 	vcvt.f32.s32	s15, s15
3418563e:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34185642:	eee5 7a24 	vfma.f32	s15, s10, s9
34185646:	ee06 ca90 	vmov	s13, ip
3418564a:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
3418564e:	ee67 7a27 	vmul.f32	s15, s14, s15
34185652:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34185656:	ee06 2a10 	vmov	s12, r2
3418565a:	eef8 6ae6 	vcvt.f32.s32	s13, s13
3418565e:	f8d3 3088 	ldr.w	r3, [r3, #136]	@ 0x88
34185662:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34185666:	f3c3 6302 	ubfx	r3, r3, #24, #3
3418566a:	ee87 5aa6 	vdiv.f32	s10, s15, s13
3418566e:	ee06 3a10 	vmov	s12, r3
34185672:	ee85 7a25 	vdiv.f32	s14, s10, s11
34185676:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
3418567a:	eec7 7a06 	vdiv.f32	s15, s14, s12
3418567e:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185682:	ee17 0a90 	vmov	r0, s15
34185686:	4770      	bx	lr
34185688:	6850      	ldr	r0, [r2, #4]
3418568a:	f010 0008 	ands.w	r0, r0, #8
3418568e:	d0a9      	beq.n	341855e4 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34185690:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185692:	4811      	ldr	r0, [pc, #68]	@ (341856d8 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34185694:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185698:	40d8      	lsrs	r0, r3
3418569a:	4770      	bx	lr
3418569c:	6850      	ldr	r0, [r2, #4]
3418569e:	f010 0008 	ands.w	r0, r0, #8
341856a2:	d09f      	beq.n	341855e4 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
341856a4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341856a6:	490c      	ldr	r1, [pc, #48]	@ (341856d8 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
341856a8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341856ac:	40d9      	lsrs	r1, r3
341856ae:	e7a9      	b.n	34185604 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
341856b0:	2000      	movs	r0, #0
341856b2:	4770      	bx	lr
341856b4:	4770      	bx	lr
341856b6:	4803      	ldr	r0, [pc, #12]	@ (341856c4 <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
341856b8:	4770      	bx	lr
341856ba:	4903      	ldr	r1, [pc, #12]	@ (341856c8 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
341856bc:	e7a2      	b.n	34185604 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
341856be:	bf00      	nop
341856c0:	56028000 	.word	0x56028000
341856c4:	00f42400 	.word	0x00f42400
341856c8:	003d0900 	.word	0x003d0900
341856cc:	02dc6c00 	.word	0x02dc6c00
341856d0:	00bb8000 	.word	0x00bb8000
341856d4:	33800000 	.word	0x33800000
341856d8:	03d09000 	.word	0x03d09000

341856dc <HAL_RCCEx_GetPLL2CLKFreq>:
341856dc:	4a55      	ldr	r2, [pc, #340]	@ (34185834 <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
341856de:	6853      	ldr	r3, [r2, #4]
341856e0:	f413 7300 	ands.w	r3, r3, #512	@ 0x200
341856e4:	d019      	beq.n	3418571a <HAL_RCCEx_GetPLL2CLKFreq+0x3e>
341856e6:	f8d2 0098 	ldr.w	r0, [r2, #152]	@ 0x98
341856ea:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
341856ee:	d02d      	beq.n	3418574c <HAL_RCCEx_GetPLL2CLKFreq+0x70>
341856f0:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
341856f4:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
341856f8:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341856fc:	d02d      	beq.n	3418575a <HAL_RCCEx_GetPLL2CLKFreq+0x7e>
341856fe:	d837      	bhi.n	34185770 <HAL_RCCEx_GetPLL2CLKFreq+0x94>
34185700:	2b00      	cmp	r3, #0
34185702:	f000 8085 	beq.w	34185810 <HAL_RCCEx_GetPLL2CLKFreq+0x134>
34185706:	6850      	ldr	r0, [r2, #4]
34185708:	f010 0004 	ands.w	r0, r0, #4
3418570c:	d024      	beq.n	34185758 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
3418570e:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185710:	059a      	lsls	r2, r3, #22
34185712:	f140 808c 	bpl.w	3418582e <HAL_RCCEx_GetPLL2CLKFreq+0x152>
34185716:	4948      	ldr	r1, [pc, #288]	@ (34185838 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
34185718:	e02e      	b.n	34185778 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
3418571a:	f8d2 0090 	ldr.w	r0, [r2, #144]	@ 0x90
3418571e:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34185722:	d012      	beq.n	3418574a <HAL_RCCEx_GetPLL2CLKFreq+0x6e>
34185724:	f8d2 1090 	ldr.w	r1, [r2, #144]	@ 0x90
34185728:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
3418572c:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34185730:	d00d      	beq.n	3418574e <HAL_RCCEx_GetPLL2CLKFreq+0x72>
34185732:	d818      	bhi.n	34185766 <HAL_RCCEx_GetPLL2CLKFreq+0x8a>
34185734:	2900      	cmp	r1, #0
34185736:	d061      	beq.n	341857fc <HAL_RCCEx_GetPLL2CLKFreq+0x120>
34185738:	6850      	ldr	r0, [r2, #4]
3418573a:	f010 0004 	ands.w	r0, r0, #4
3418573e:	d00b      	beq.n	34185758 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34185740:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185742:	059b      	lsls	r3, r3, #22
34185744:	d471      	bmi.n	3418582a <HAL_RCCEx_GetPLL2CLKFreq+0x14e>
34185746:	483d      	ldr	r0, [pc, #244]	@ (3418583c <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34185748:	4770      	bx	lr
3418574a:	4770      	bx	lr
3418574c:	4770      	bx	lr
3418574e:	6850      	ldr	r0, [r2, #4]
34185750:	f010 0010 	ands.w	r0, r0, #16
34185754:	d068      	beq.n	34185828 <HAL_RCCEx_GetPLL2CLKFreq+0x14c>
34185756:	483a      	ldr	r0, [pc, #232]	@ (34185840 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34185758:	4770      	bx	lr
3418575a:	6850      	ldr	r0, [r2, #4]
3418575c:	f010 0010 	ands.w	r0, r0, #16
34185760:	d0fa      	beq.n	34185758 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34185762:	4937      	ldr	r1, [pc, #220]	@ (34185840 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34185764:	e008      	b.n	34185778 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34185766:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
3418576a:	d15b      	bne.n	34185824 <HAL_RCCEx_GetPLL2CLKFreq+0x148>
3418576c:	4835      	ldr	r0, [pc, #212]	@ (34185844 <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
3418576e:	4770      	bx	lr
34185770:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185774:	d156      	bne.n	34185824 <HAL_RCCEx_GetPLL2CLKFreq+0x148>
34185776:	4933      	ldr	r1, [pc, #204]	@ (34185844 <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34185778:	4b2e      	ldr	r3, [pc, #184]	@ (34185834 <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
3418577a:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
3418577e:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34185782:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34185786:	4660      	mov	r0, ip
34185788:	d0e6      	beq.n	34185758 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
3418578a:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
3418578e:	f8d3 0094 	ldr.w	r0, [r3, #148]	@ 0x94
34185792:	f3c2 220b 	ubfx	r2, r2, #8, #12
34185796:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
3418579a:	ee07 0a10 	vmov	s14, r0
3418579e:	ee07 2a90 	vmov	s15, r2
341857a2:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
341857a6:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185848 <HAL_RCCEx_GetPLL2CLKFreq+0x16c>
341857aa:	ee07 1a10 	vmov	s14, r1
341857ae:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341857b2:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341857b6:	eee5 7a24 	vfma.f32	s15, s10, s9
341857ba:	ee06 ca90 	vmov	s13, ip
341857be:	f8d3 2098 	ldr.w	r2, [r3, #152]	@ 0x98
341857c2:	ee67 7a27 	vmul.f32	s15, s14, s15
341857c6:	f3c2 62c2 	ubfx	r2, r2, #27, #3
341857ca:	ee06 2a10 	vmov	s12, r2
341857ce:	eef8 6ae6 	vcvt.f32.s32	s13, s13
341857d2:	f8d3 3098 	ldr.w	r3, [r3, #152]	@ 0x98
341857d6:	eef8 5ac6 	vcvt.f32.s32	s11, s12
341857da:	f3c3 6302 	ubfx	r3, r3, #24, #3
341857de:	ee87 5aa6 	vdiv.f32	s10, s15, s13
341857e2:	ee06 3a10 	vmov	s12, r3
341857e6:	ee85 7a25 	vdiv.f32	s14, s10, s11
341857ea:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
341857ee:	eec7 7a06 	vdiv.f32	s15, s14, s12
341857f2:	eefc 7ae7 	vcvt.u32.f32	s15, s15
341857f6:	ee17 0a90 	vmov	r0, s15
341857fa:	4770      	bx	lr
341857fc:	6850      	ldr	r0, [r2, #4]
341857fe:	f010 0008 	ands.w	r0, r0, #8
34185802:	d0a9      	beq.n	34185758 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34185804:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185806:	4811      	ldr	r0, [pc, #68]	@ (3418584c <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
34185808:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418580c:	40d8      	lsrs	r0, r3
3418580e:	4770      	bx	lr
34185810:	6850      	ldr	r0, [r2, #4]
34185812:	f010 0008 	ands.w	r0, r0, #8
34185816:	d09f      	beq.n	34185758 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34185818:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418581a:	490c      	ldr	r1, [pc, #48]	@ (3418584c <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
3418581c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185820:	40d9      	lsrs	r1, r3
34185822:	e7a9      	b.n	34185778 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34185824:	2000      	movs	r0, #0
34185826:	4770      	bx	lr
34185828:	4770      	bx	lr
3418582a:	4803      	ldr	r0, [pc, #12]	@ (34185838 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
3418582c:	4770      	bx	lr
3418582e:	4903      	ldr	r1, [pc, #12]	@ (3418583c <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34185830:	e7a2      	b.n	34185778 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34185832:	bf00      	nop
34185834:	56028000 	.word	0x56028000
34185838:	00f42400 	.word	0x00f42400
3418583c:	003d0900 	.word	0x003d0900
34185840:	02dc6c00 	.word	0x02dc6c00
34185844:	00bb8000 	.word	0x00bb8000
34185848:	33800000 	.word	0x33800000
3418584c:	03d09000 	.word	0x03d09000

34185850 <HAL_RCCEx_GetPLL3CLKFreq>:
34185850:	4a55      	ldr	r2, [pc, #340]	@ (341859a8 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
34185852:	6853      	ldr	r3, [r2, #4]
34185854:	f413 6380 	ands.w	r3, r3, #1024	@ 0x400
34185858:	d019      	beq.n	3418588e <HAL_RCCEx_GetPLL3CLKFreq+0x3e>
3418585a:	f8d2 00a8 	ldr.w	r0, [r2, #168]	@ 0xa8
3418585e:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34185862:	d02d      	beq.n	341858c0 <HAL_RCCEx_GetPLL3CLKFreq+0x70>
34185864:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34185868:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
3418586c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185870:	d02d      	beq.n	341858ce <HAL_RCCEx_GetPLL3CLKFreq+0x7e>
34185872:	d837      	bhi.n	341858e4 <HAL_RCCEx_GetPLL3CLKFreq+0x94>
34185874:	2b00      	cmp	r3, #0
34185876:	f000 8085 	beq.w	34185984 <HAL_RCCEx_GetPLL3CLKFreq+0x134>
3418587a:	6850      	ldr	r0, [r2, #4]
3418587c:	f010 0004 	ands.w	r0, r0, #4
34185880:	d024      	beq.n	341858cc <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185882:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185884:	059a      	lsls	r2, r3, #22
34185886:	f140 808c 	bpl.w	341859a2 <HAL_RCCEx_GetPLL3CLKFreq+0x152>
3418588a:	4948      	ldr	r1, [pc, #288]	@ (341859ac <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
3418588c:	e02e      	b.n	341858ec <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
3418588e:	f8d2 00a0 	ldr.w	r0, [r2, #160]	@ 0xa0
34185892:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34185896:	d012      	beq.n	341858be <HAL_RCCEx_GetPLL3CLKFreq+0x6e>
34185898:	f8d2 10a0 	ldr.w	r1, [r2, #160]	@ 0xa0
3418589c:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
341858a0:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341858a4:	d00d      	beq.n	341858c2 <HAL_RCCEx_GetPLL3CLKFreq+0x72>
341858a6:	d818      	bhi.n	341858da <HAL_RCCEx_GetPLL3CLKFreq+0x8a>
341858a8:	2900      	cmp	r1, #0
341858aa:	d061      	beq.n	34185970 <HAL_RCCEx_GetPLL3CLKFreq+0x120>
341858ac:	6850      	ldr	r0, [r2, #4]
341858ae:	f010 0004 	ands.w	r0, r0, #4
341858b2:	d00b      	beq.n	341858cc <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
341858b4:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341858b6:	059b      	lsls	r3, r3, #22
341858b8:	d471      	bmi.n	3418599e <HAL_RCCEx_GetPLL3CLKFreq+0x14e>
341858ba:	483d      	ldr	r0, [pc, #244]	@ (341859b0 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
341858bc:	4770      	bx	lr
341858be:	4770      	bx	lr
341858c0:	4770      	bx	lr
341858c2:	6850      	ldr	r0, [r2, #4]
341858c4:	f010 0010 	ands.w	r0, r0, #16
341858c8:	d068      	beq.n	3418599c <HAL_RCCEx_GetPLL3CLKFreq+0x14c>
341858ca:	483a      	ldr	r0, [pc, #232]	@ (341859b4 <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
341858cc:	4770      	bx	lr
341858ce:	6850      	ldr	r0, [r2, #4]
341858d0:	f010 0010 	ands.w	r0, r0, #16
341858d4:	d0fa      	beq.n	341858cc <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
341858d6:	4937      	ldr	r1, [pc, #220]	@ (341859b4 <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
341858d8:	e008      	b.n	341858ec <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
341858da:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341858de:	d15b      	bne.n	34185998 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
341858e0:	4835      	ldr	r0, [pc, #212]	@ (341859b8 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
341858e2:	4770      	bx	lr
341858e4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341858e8:	d156      	bne.n	34185998 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
341858ea:	4933      	ldr	r1, [pc, #204]	@ (341859b8 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
341858ec:	4b2e      	ldr	r3, [pc, #184]	@ (341859a8 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
341858ee:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
341858f2:	f3c2 5c05 	ubfx	ip, r2, #20, #6
341858f6:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
341858fa:	4660      	mov	r0, ip
341858fc:	d0e6      	beq.n	341858cc <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
341858fe:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
34185902:	f8d3 00a4 	ldr.w	r0, [r3, #164]	@ 0xa4
34185906:	f3c2 220b 	ubfx	r2, r2, #8, #12
3418590a:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
3418590e:	ee07 0a10 	vmov	s14, r0
34185912:	ee07 2a90 	vmov	s15, r2
34185916:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
3418591a:	eddf 4a28 	vldr	s9, [pc, #160]	@ 341859bc <HAL_RCCEx_GetPLL3CLKFreq+0x16c>
3418591e:	ee07 1a10 	vmov	s14, r1
34185922:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34185926:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
3418592a:	eee5 7a24 	vfma.f32	s15, s10, s9
3418592e:	ee06 ca90 	vmov	s13, ip
34185932:	f8d3 20a8 	ldr.w	r2, [r3, #168]	@ 0xa8
34185936:	ee67 7a27 	vmul.f32	s15, s14, s15
3418593a:	f3c2 62c2 	ubfx	r2, r2, #27, #3
3418593e:	ee06 2a10 	vmov	s12, r2
34185942:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34185946:	f8d3 30a8 	ldr.w	r3, [r3, #168]	@ 0xa8
3418594a:	eef8 5ac6 	vcvt.f32.s32	s11, s12
3418594e:	f3c3 6302 	ubfx	r3, r3, #24, #3
34185952:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34185956:	ee06 3a10 	vmov	s12, r3
3418595a:	ee85 7a25 	vdiv.f32	s14, s10, s11
3418595e:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34185962:	eec7 7a06 	vdiv.f32	s15, s14, s12
34185966:	eefc 7ae7 	vcvt.u32.f32	s15, s15
3418596a:	ee17 0a90 	vmov	r0, s15
3418596e:	4770      	bx	lr
34185970:	6850      	ldr	r0, [r2, #4]
34185972:	f010 0008 	ands.w	r0, r0, #8
34185976:	d0a9      	beq.n	341858cc <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185978:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418597a:	4811      	ldr	r0, [pc, #68]	@ (341859c0 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
3418597c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185980:	40d8      	lsrs	r0, r3
34185982:	4770      	bx	lr
34185984:	6850      	ldr	r0, [r2, #4]
34185986:	f010 0008 	ands.w	r0, r0, #8
3418598a:	d09f      	beq.n	341858cc <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418598c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418598e:	490c      	ldr	r1, [pc, #48]	@ (341859c0 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34185990:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185994:	40d9      	lsrs	r1, r3
34185996:	e7a9      	b.n	341858ec <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185998:	2000      	movs	r0, #0
3418599a:	4770      	bx	lr
3418599c:	4770      	bx	lr
3418599e:	4803      	ldr	r0, [pc, #12]	@ (341859ac <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
341859a0:	4770      	bx	lr
341859a2:	4903      	ldr	r1, [pc, #12]	@ (341859b0 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
341859a4:	e7a2      	b.n	341858ec <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
341859a6:	bf00      	nop
341859a8:	56028000 	.word	0x56028000
341859ac:	00f42400 	.word	0x00f42400
341859b0:	003d0900 	.word	0x003d0900
341859b4:	02dc6c00 	.word	0x02dc6c00
341859b8:	00bb8000 	.word	0x00bb8000
341859bc:	33800000 	.word	0x33800000
341859c0:	03d09000 	.word	0x03d09000

341859c4 <HAL_RCCEx_GetPLL4CLKFreq>:
341859c4:	4a55      	ldr	r2, [pc, #340]	@ (34185b1c <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
341859c6:	6853      	ldr	r3, [r2, #4]
341859c8:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
341859cc:	d019      	beq.n	34185a02 <HAL_RCCEx_GetPLL4CLKFreq+0x3e>
341859ce:	f8d2 00b8 	ldr.w	r0, [r2, #184]	@ 0xb8
341859d2:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
341859d6:	d02d      	beq.n	34185a34 <HAL_RCCEx_GetPLL4CLKFreq+0x70>
341859d8:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
341859dc:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
341859e0:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341859e4:	d02d      	beq.n	34185a42 <HAL_RCCEx_GetPLL4CLKFreq+0x7e>
341859e6:	d837      	bhi.n	34185a58 <HAL_RCCEx_GetPLL4CLKFreq+0x94>
341859e8:	2b00      	cmp	r3, #0
341859ea:	f000 8085 	beq.w	34185af8 <HAL_RCCEx_GetPLL4CLKFreq+0x134>
341859ee:	6850      	ldr	r0, [r2, #4]
341859f0:	f010 0004 	ands.w	r0, r0, #4
341859f4:	d024      	beq.n	34185a40 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341859f6:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341859f8:	059a      	lsls	r2, r3, #22
341859fa:	f140 808c 	bpl.w	34185b16 <HAL_RCCEx_GetPLL4CLKFreq+0x152>
341859fe:	4948      	ldr	r1, [pc, #288]	@ (34185b20 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
34185a00:	e02e      	b.n	34185a60 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185a02:	f8d2 00b0 	ldr.w	r0, [r2, #176]	@ 0xb0
34185a06:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34185a0a:	d012      	beq.n	34185a32 <HAL_RCCEx_GetPLL4CLKFreq+0x6e>
34185a0c:	f8d2 10b0 	ldr.w	r1, [r2, #176]	@ 0xb0
34185a10:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34185a14:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34185a18:	d00d      	beq.n	34185a36 <HAL_RCCEx_GetPLL4CLKFreq+0x72>
34185a1a:	d818      	bhi.n	34185a4e <HAL_RCCEx_GetPLL4CLKFreq+0x8a>
34185a1c:	2900      	cmp	r1, #0
34185a1e:	d061      	beq.n	34185ae4 <HAL_RCCEx_GetPLL4CLKFreq+0x120>
34185a20:	6850      	ldr	r0, [r2, #4]
34185a22:	f010 0004 	ands.w	r0, r0, #4
34185a26:	d00b      	beq.n	34185a40 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185a28:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185a2a:	059b      	lsls	r3, r3, #22
34185a2c:	d471      	bmi.n	34185b12 <HAL_RCCEx_GetPLL4CLKFreq+0x14e>
34185a2e:	483d      	ldr	r0, [pc, #244]	@ (34185b24 <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
34185a30:	4770      	bx	lr
34185a32:	4770      	bx	lr
34185a34:	4770      	bx	lr
34185a36:	6850      	ldr	r0, [r2, #4]
34185a38:	f010 0010 	ands.w	r0, r0, #16
34185a3c:	d068      	beq.n	34185b10 <HAL_RCCEx_GetPLL4CLKFreq+0x14c>
34185a3e:	483a      	ldr	r0, [pc, #232]	@ (34185b28 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
34185a40:	4770      	bx	lr
34185a42:	6850      	ldr	r0, [r2, #4]
34185a44:	f010 0010 	ands.w	r0, r0, #16
34185a48:	d0fa      	beq.n	34185a40 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185a4a:	4937      	ldr	r1, [pc, #220]	@ (34185b28 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
34185a4c:	e008      	b.n	34185a60 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185a4e:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34185a52:	d15b      	bne.n	34185b0c <HAL_RCCEx_GetPLL4CLKFreq+0x148>
34185a54:	4835      	ldr	r0, [pc, #212]	@ (34185b2c <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
34185a56:	4770      	bx	lr
34185a58:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185a5c:	d156      	bne.n	34185b0c <HAL_RCCEx_GetPLL4CLKFreq+0x148>
34185a5e:	4933      	ldr	r1, [pc, #204]	@ (34185b2c <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
34185a60:	4b2e      	ldr	r3, [pc, #184]	@ (34185b1c <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
34185a62:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34185a66:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34185a6a:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34185a6e:	4660      	mov	r0, ip
34185a70:	d0e6      	beq.n	34185a40 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185a72:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34185a76:	f8d3 00b4 	ldr.w	r0, [r3, #180]	@ 0xb4
34185a7a:	f3c2 220b 	ubfx	r2, r2, #8, #12
34185a7e:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34185a82:	ee07 0a10 	vmov	s14, r0
34185a86:	ee07 2a90 	vmov	s15, r2
34185a8a:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34185a8e:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185b30 <HAL_RCCEx_GetPLL4CLKFreq+0x16c>
34185a92:	ee07 1a10 	vmov	s14, r1
34185a96:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34185a9a:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34185a9e:	eee5 7a24 	vfma.f32	s15, s10, s9
34185aa2:	ee06 ca90 	vmov	s13, ip
34185aa6:	f8d3 20b8 	ldr.w	r2, [r3, #184]	@ 0xb8
34185aaa:	ee67 7a27 	vmul.f32	s15, s14, s15
34185aae:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34185ab2:	ee06 2a10 	vmov	s12, r2
34185ab6:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34185aba:	f8d3 30b8 	ldr.w	r3, [r3, #184]	@ 0xb8
34185abe:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34185ac2:	f3c3 6302 	ubfx	r3, r3, #24, #3
34185ac6:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34185aca:	ee06 3a10 	vmov	s12, r3
34185ace:	ee85 7a25 	vdiv.f32	s14, s10, s11
34185ad2:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34185ad6:	eec7 7a06 	vdiv.f32	s15, s14, s12
34185ada:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185ade:	ee17 0a90 	vmov	r0, s15
34185ae2:	4770      	bx	lr
34185ae4:	6850      	ldr	r0, [r2, #4]
34185ae6:	f010 0008 	ands.w	r0, r0, #8
34185aea:	d0a9      	beq.n	34185a40 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185aec:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185aee:	4811      	ldr	r0, [pc, #68]	@ (34185b34 <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
34185af0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185af4:	40d8      	lsrs	r0, r3
34185af6:	4770      	bx	lr
34185af8:	6850      	ldr	r0, [r2, #4]
34185afa:	f010 0008 	ands.w	r0, r0, #8
34185afe:	d09f      	beq.n	34185a40 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185b00:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185b02:	490c      	ldr	r1, [pc, #48]	@ (34185b34 <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
34185b04:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185b08:	40d9      	lsrs	r1, r3
34185b0a:	e7a9      	b.n	34185a60 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185b0c:	2000      	movs	r0, #0
34185b0e:	4770      	bx	lr
34185b10:	4770      	bx	lr
34185b12:	4803      	ldr	r0, [pc, #12]	@ (34185b20 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
34185b14:	4770      	bx	lr
34185b16:	4903      	ldr	r1, [pc, #12]	@ (34185b24 <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
34185b18:	e7a2      	b.n	34185a60 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185b1a:	bf00      	nop
34185b1c:	56028000 	.word	0x56028000
34185b20:	00f42400 	.word	0x00f42400
34185b24:	003d0900 	.word	0x003d0900
34185b28:	02dc6c00 	.word	0x02dc6c00
34185b2c:	00bb8000 	.word	0x00bb8000
34185b30:	33800000 	.word	0x33800000
34185b34:	03d09000 	.word	0x03d09000

34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>:
34185b38:	4b43      	ldr	r3, [pc, #268]	@ (34185c48 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b3a:	f8d3 0248 	ldr.w	r0, [r3, #584]	@ 0x248
34185b3e:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185b42:	d00d      	beq.n	34185b60 <RCCEx_GetCLKPCLKFreq.constprop.0+0x28>
34185b44:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
34185b48:	b510      	push	{r4, lr}
34185b4a:	f003 0307 	and.w	r3, r3, #7
34185b4e:	3b01      	subs	r3, #1
34185b50:	2b06      	cmp	r3, #6
34185b52:	d86c      	bhi.n	34185c2e <RCCEx_GetCLKPCLKFreq.constprop.0+0xf6>
34185b54:	e8df f003 	tbb	[pc, r3]
34185b58:	291e1710 	.word	0x291e1710
34185b5c:	3f34      	.short	0x3f34
34185b5e:	05          	.byte	0x05
34185b5f:	00          	.byte	0x00
34185b60:	4770      	bx	lr
34185b62:	4b39      	ldr	r3, [pc, #228]	@ (34185c48 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b64:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185b68:	f410 2000 	ands.w	r0, r0, #524288	@ 0x80000
34185b6c:	d00a      	beq.n	34185b84 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185b6e:	f8d3 0110 	ldr.w	r0, [r3, #272]	@ 0x110
34185b72:	f8d3 3110 	ldr.w	r3, [r3, #272]	@ 0x110
34185b76:	e038      	b.n	34185bea <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185b78:	4b33      	ldr	r3, [pc, #204]	@ (34185c48 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b7a:	6858      	ldr	r0, [r3, #4]
34185b7c:	f010 0004 	ands.w	r0, r0, #4
34185b80:	d000      	beq.n	34185b84 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185b82:	4832      	ldr	r0, [pc, #200]	@ (34185c4c <RCCEx_GetCLKPCLKFreq.constprop.0+0x114>)
34185b84:	bd10      	pop	{r4, pc}
34185b86:	4b30      	ldr	r3, [pc, #192]	@ (34185c48 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b88:	6858      	ldr	r0, [r3, #4]
34185b8a:	f010 0010 	ands.w	r0, r0, #16
34185b8e:	d0f9      	beq.n	34185b84 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185b90:	482f      	ldr	r0, [pc, #188]	@ (34185c50 <RCCEx_GetCLKPCLKFreq.constprop.0+0x118>)
34185b92:	bd10      	pop	{r4, pc}
34185b94:	4b2c      	ldr	r3, [pc, #176]	@ (34185c48 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185b96:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185b9a:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
34185b9e:	d0f1      	beq.n	34185b84 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185ba0:	f8d3 010c 	ldr.w	r0, [r3, #268]	@ 0x10c
34185ba4:	f8d3 310c 	ldr.w	r3, [r3, #268]	@ 0x10c
34185ba8:	e01f      	b.n	34185bea <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185baa:	4b27      	ldr	r3, [pc, #156]	@ (34185c48 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185bac:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185bb0:	f010 0010 	ands.w	r0, r0, #16
34185bb4:	d0e6      	beq.n	34185b84 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185bb6:	f8d3 00d4 	ldr.w	r0, [r3, #212]	@ 0xd4
34185bba:	f8d3 30d4 	ldr.w	r3, [r3, #212]	@ 0xd4
34185bbe:	e014      	b.n	34185bea <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185bc0:	4b21      	ldr	r3, [pc, #132]	@ (34185c48 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185bc2:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185bc6:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34185bca:	d0db      	beq.n	34185b84 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185bcc:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34185bd0:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
34185bd4:	e009      	b.n	34185bea <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185bd6:	4b1c      	ldr	r3, [pc, #112]	@ (34185c48 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185bd8:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185bdc:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185be0:	d0d0      	beq.n	34185b84 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185be2:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185be6:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185bea:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185bee:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185bf2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185bf6:	f100 0401 	add.w	r4, r0, #1
34185bfa:	d00e      	beq.n	34185c1a <RCCEx_GetCLKPCLKFreq.constprop.0+0xe2>
34185bfc:	d805      	bhi.n	34185c0a <RCCEx_GetCLKPCLKFreq.constprop.0+0xd2>
34185bfe:	b18b      	cbz	r3, 34185c24 <RCCEx_GetCLKPCLKFreq.constprop.0+0xec>
34185c00:	f7ff fd6c 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34185c04:	fbb0 f0f4 	udiv	r0, r0, r4
34185c08:	bd10      	pop	{r4, pc}
34185c0a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185c0e:	d113      	bne.n	34185c38 <RCCEx_GetCLKPCLKFreq.constprop.0+0x100>
34185c10:	f7ff fed8 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34185c14:	fbb0 f0f4 	udiv	r0, r0, r4
34185c18:	bd10      	pop	{r4, pc}
34185c1a:	f7ff fe19 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34185c1e:	fbb0 f0f4 	udiv	r0, r0, r4
34185c22:	bd10      	pop	{r4, pc}
34185c24:	f7ff fca0 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34185c28:	fbb0 f0f4 	udiv	r0, r0, r4
34185c2c:	bd10      	pop	{r4, pc}
34185c2e:	4a06      	ldr	r2, [pc, #24]	@ (34185c48 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185c30:	6853      	ldr	r3, [r2, #4]
34185c32:	f013 0308 	ands.w	r3, r3, #8
34185c36:	d101      	bne.n	34185c3c <RCCEx_GetCLKPCLKFreq.constprop.0+0x104>
34185c38:	2000      	movs	r0, #0
34185c3a:	bd10      	pop	{r4, pc}
34185c3c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185c3e:	4805      	ldr	r0, [pc, #20]	@ (34185c54 <RCCEx_GetCLKPCLKFreq.constprop.0+0x11c>)
34185c40:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185c44:	40d8      	lsrs	r0, r3
34185c46:	bd10      	pop	{r4, pc}
34185c48:	56028000 	.word	0x56028000
34185c4c:	003d0900 	.word	0x003d0900
34185c50:	02dc6c00 	.word	0x02dc6c00
34185c54:	03d09000 	.word	0x03d09000

34185c58 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>:
34185c58:	4b35      	ldr	r3, [pc, #212]	@ (34185d30 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185c5a:	b510      	push	{r4, lr}
34185c5c:	f8d3 3164 	ldr.w	r3, [r3, #356]	@ 0x164
34185c60:	f003 0307 	and.w	r3, r3, #7
34185c64:	2b06      	cmp	r3, #6
34185c66:	d860      	bhi.n	34185d2a <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
34185c68:	e8df f003 	tbb	[pc, r3]
34185c6c:	30161206 	.word	0x30161206
34185c70:	423b      	.short	0x423b
34185c72:	04          	.byte	0x04
34185c73:	00          	.byte	0x00
34185c74:	482f      	ldr	r0, [pc, #188]	@ (34185d34 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xdc>)
34185c76:	bd10      	pop	{r4, pc}
34185c78:	f7fd fbf2 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34185c7c:	4b2c      	ldr	r3, [pc, #176]	@ (34185d30 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185c7e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185c80:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185c82:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185c86:	f003 0307 	and.w	r3, r3, #7
34185c8a:	40d0      	lsrs	r0, r2
34185c8c:	40d8      	lsrs	r0, r3
34185c8e:	bd10      	pop	{r4, pc}
34185c90:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185c94:	f7ff bf50 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185c98:	4b25      	ldr	r3, [pc, #148]	@ (34185d30 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185c9a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185c9e:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185ca2:	d0e8      	beq.n	34185c76 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185ca4:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34185ca8:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
34185cac:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185cb0:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185cb4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185cb8:	f100 0401 	add.w	r4, r0, #1
34185cbc:	d030      	beq.n	34185d20 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xc8>
34185cbe:	d827      	bhi.n	34185d10 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xb8>
34185cc0:	b30b      	cbz	r3, 34185d06 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xae>
34185cc2:	f7ff fd0b 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34185cc6:	fbb0 f0f4 	udiv	r0, r0, r4
34185cca:	bd10      	pop	{r4, pc}
34185ccc:	4b18      	ldr	r3, [pc, #96]	@ (34185d30 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185cce:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185cd2:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185cd6:	d0ce      	beq.n	34185c76 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185cd8:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185cdc:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185ce0:	e7e4      	b.n	34185cac <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x54>
34185ce2:	4b13      	ldr	r3, [pc, #76]	@ (34185d30 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185ce4:	6858      	ldr	r0, [r3, #4]
34185ce6:	f010 0004 	ands.w	r0, r0, #4
34185cea:	d0c4      	beq.n	34185c76 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185cec:	4812      	ldr	r0, [pc, #72]	@ (34185d38 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe0>)
34185cee:	bd10      	pop	{r4, pc}
34185cf0:	4b0f      	ldr	r3, [pc, #60]	@ (34185d30 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185cf2:	6858      	ldr	r0, [r3, #4]
34185cf4:	f010 0008 	ands.w	r0, r0, #8
34185cf8:	d0bd      	beq.n	34185c76 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185cfa:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185cfc:	480f      	ldr	r0, [pc, #60]	@ (34185d3c <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe4>)
34185cfe:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185d02:	40d8      	lsrs	r0, r3
34185d04:	bd10      	pop	{r4, pc}
34185d06:	f7ff fc2f 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34185d0a:	fbb0 f0f4 	udiv	r0, r0, r4
34185d0e:	bd10      	pop	{r4, pc}
34185d10:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185d14:	d109      	bne.n	34185d2a <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
34185d16:	f7ff fe55 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34185d1a:	fbb0 f0f4 	udiv	r0, r0, r4
34185d1e:	bd10      	pop	{r4, pc}
34185d20:	f7ff fd96 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34185d24:	fbb0 f0f4 	udiv	r0, r0, r4
34185d28:	bd10      	pop	{r4, pc}
34185d2a:	2000      	movs	r0, #0
34185d2c:	bd10      	pop	{r4, pc}
34185d2e:	bf00      	nop
34185d30:	56028000 	.word	0x56028000
34185d34:	00bb8000 	.word	0x00bb8000
34185d38:	003d0900 	.word	0x003d0900
34185d3c:	03d09000 	.word	0x03d09000

34185d40 <RCCEx_GetXSPICLKFreq>:
34185d40:	2303      	movs	r3, #3
34185d42:	4a3e      	ldr	r2, [pc, #248]	@ (34185e3c <RCCEx_GetXSPICLKFreq+0xfc>)
34185d44:	b510      	push	{r4, lr}
34185d46:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
34185d4a:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185d4e:	4093      	lsls	r3, r2
34185d50:	4023      	ands	r3, r4
34185d52:	493b      	ldr	r1, [pc, #236]	@ (34185e40 <RCCEx_GetXSPICLKFreq+0x100>)
34185d54:	40d3      	lsrs	r3, r2
34185d56:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185d5a:	4288      	cmp	r0, r1
34185d5c:	d02b      	beq.n	34185db6 <RCCEx_GetXSPICLKFreq+0x76>
34185d5e:	d815      	bhi.n	34185d8c <RCCEx_GetXSPICLKFreq+0x4c>
34185d60:	4b38      	ldr	r3, [pc, #224]	@ (34185e44 <RCCEx_GetXSPICLKFreq+0x104>)
34185d62:	4298      	cmp	r0, r3
34185d64:	d039      	beq.n	34185dda <RCCEx_GetXSPICLKFreq+0x9a>
34185d66:	d831      	bhi.n	34185dcc <RCCEx_GetXSPICLKFreq+0x8c>
34185d68:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185d6c:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185d70:	429a      	cmp	r2, r3
34185d72:	d003      	beq.n	34185d7c <RCCEx_GetXSPICLKFreq+0x3c>
34185d74:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185d78:	4298      	cmp	r0, r3
34185d7a:	d112      	bne.n	34185da2 <RCCEx_GetXSPICLKFreq+0x62>
34185d7c:	f7fd fb70 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34185d80:	4b2e      	ldr	r3, [pc, #184]	@ (34185e3c <RCCEx_GetXSPICLKFreq+0xfc>)
34185d82:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185d84:	f3c3 5302 	ubfx	r3, r3, #20, #3
34185d88:	40d8      	lsrs	r0, r3
34185d8a:	bd10      	pop	{r4, pc}
34185d8c:	4b2e      	ldr	r3, [pc, #184]	@ (34185e48 <RCCEx_GetXSPICLKFreq+0x108>)
34185d8e:	4298      	cmp	r0, r3
34185d90:	d027      	beq.n	34185de2 <RCCEx_GetXSPICLKFreq+0xa2>
34185d92:	d908      	bls.n	34185da6 <RCCEx_GetXSPICLKFreq+0x66>
34185d94:	4b2d      	ldr	r3, [pc, #180]	@ (34185e4c <RCCEx_GetXSPICLKFreq+0x10c>)
34185d96:	4298      	cmp	r0, r3
34185d98:	d023      	beq.n	34185de2 <RCCEx_GetXSPICLKFreq+0xa2>
34185d9a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185d9e:	4298      	cmp	r0, r3
34185da0:	d01f      	beq.n	34185de2 <RCCEx_GetXSPICLKFreq+0xa2>
34185da2:	2000      	movs	r0, #0
34185da4:	bd10      	pop	{r4, pc}
34185da6:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34185daa:	4298      	cmp	r0, r3
34185dac:	d003      	beq.n	34185db6 <RCCEx_GetXSPICLKFreq+0x76>
34185dae:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185db2:	4298      	cmp	r0, r3
34185db4:	d1f5      	bne.n	34185da2 <RCCEx_GetXSPICLKFreq+0x62>
34185db6:	4b21      	ldr	r3, [pc, #132]	@ (34185e3c <RCCEx_GetXSPICLKFreq+0xfc>)
34185db8:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185dbc:	f010 0004 	ands.w	r0, r0, #4
34185dc0:	d0e3      	beq.n	34185d8a <RCCEx_GetXSPICLKFreq+0x4a>
34185dc2:	f8d3 00cc 	ldr.w	r0, [r3, #204]	@ 0xcc
34185dc6:	f8d3 30cc 	ldr.w	r3, [r3, #204]	@ 0xcc
34185dca:	e014      	b.n	34185df6 <RCCEx_GetXSPICLKFreq+0xb6>
34185dcc:	4b20      	ldr	r3, [pc, #128]	@ (34185e50 <RCCEx_GetXSPICLKFreq+0x110>)
34185dce:	4298      	cmp	r0, r3
34185dd0:	d003      	beq.n	34185dda <RCCEx_GetXSPICLKFreq+0x9a>
34185dd2:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185dd6:	4298      	cmp	r0, r3
34185dd8:	d1e3      	bne.n	34185da2 <RCCEx_GetXSPICLKFreq+0x62>
34185dda:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185dde:	f7ff beab 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185de2:	4b16      	ldr	r3, [pc, #88]	@ (34185e3c <RCCEx_GetXSPICLKFreq+0xfc>)
34185de4:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185de8:	f010 0008 	ands.w	r0, r0, #8
34185dec:	d0cd      	beq.n	34185d8a <RCCEx_GetXSPICLKFreq+0x4a>
34185dee:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
34185df2:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
34185df6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185dfa:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185dfe:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185e02:	f100 0401 	add.w	r4, r0, #1
34185e06:	d013      	beq.n	34185e30 <RCCEx_GetXSPICLKFreq+0xf0>
34185e08:	d805      	bhi.n	34185e16 <RCCEx_GetXSPICLKFreq+0xd6>
34185e0a:	b163      	cbz	r3, 34185e26 <RCCEx_GetXSPICLKFreq+0xe6>
34185e0c:	f7ff fc66 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34185e10:	fbb0 f0f4 	udiv	r0, r0, r4
34185e14:	bd10      	pop	{r4, pc}
34185e16:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185e1a:	d1c2      	bne.n	34185da2 <RCCEx_GetXSPICLKFreq+0x62>
34185e1c:	f7ff fdd2 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34185e20:	fbb0 f0f4 	udiv	r0, r0, r4
34185e24:	bd10      	pop	{r4, pc}
34185e26:	f7ff fb9f 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34185e2a:	fbb0 f0f4 	udiv	r0, r0, r4
34185e2e:	bd10      	pop	{r4, pc}
34185e30:	f7ff fd0e 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34185e34:	fbb0 f0f4 	udiv	r0, r0, r4
34185e38:	bd10      	pop	{r4, pc}
34185e3a:	bf00      	nop
34185e3c:	56028000 	.word	0x56028000
34185e40:	03020014 	.word	0x03020014
34185e44:	03010014 	.word	0x03010014
34185e48:	03030014 	.word	0x03030014
34185e4c:	03030414 	.word	0x03030414
34185e50:	03010414 	.word	0x03010414

34185e54 <RCCEx_GetOTGPHYCLKFreq>:
34185e54:	2303      	movs	r3, #3
34185e56:	4a36      	ldr	r2, [pc, #216]	@ (34185f30 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185e58:	b510      	push	{r4, lr}
34185e5a:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
34185e5e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185e62:	4093      	lsls	r3, r2
34185e64:	4023      	ands	r3, r4
34185e66:	4933      	ldr	r1, [pc, #204]	@ (34185f34 <RCCEx_GetOTGPHYCLKFreq+0xe0>)
34185e68:	40d3      	lsrs	r3, r2
34185e6a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185e6e:	4288      	cmp	r0, r1
34185e70:	d020      	beq.n	34185eb4 <RCCEx_GetOTGPHYCLKFreq+0x60>
34185e72:	d812      	bhi.n	34185e9a <RCCEx_GetOTGPHYCLKFreq+0x46>
34185e74:	4b30      	ldr	r3, [pc, #192]	@ (34185f38 <RCCEx_GetOTGPHYCLKFreq+0xe4>)
34185e76:	4298      	cmp	r0, r3
34185e78:	d043      	beq.n	34185f02 <RCCEx_GetOTGPHYCLKFreq+0xae>
34185e7a:	d83f      	bhi.n	34185efc <RCCEx_GetOTGPHYCLKFreq+0xa8>
34185e7c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185e80:	4298      	cmp	r0, r3
34185e82:	d003      	beq.n	34185e8c <RCCEx_GetOTGPHYCLKFreq+0x38>
34185e84:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185e88:	4298      	cmp	r0, r3
34185e8a:	d111      	bne.n	34185eb0 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185e8c:	4b28      	ldr	r3, [pc, #160]	@ (34185f30 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185e8e:	6858      	ldr	r0, [r3, #4]
34185e90:	f010 0010 	ands.w	r0, r0, #16
34185e94:	d000      	beq.n	34185e98 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185e96:	4829      	ldr	r0, [pc, #164]	@ (34185f3c <RCCEx_GetOTGPHYCLKFreq+0xe8>)
34185e98:	bd10      	pop	{r4, pc}
34185e9a:	4b29      	ldr	r3, [pc, #164]	@ (34185f40 <RCCEx_GetOTGPHYCLKFreq+0xec>)
34185e9c:	4298      	cmp	r0, r3
34185e9e:	d023      	beq.n	34185ee8 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185ea0:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185ea4:	4298      	cmp	r0, r3
34185ea6:	d01f      	beq.n	34185ee8 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185ea8:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185eac:	4298      	cmp	r0, r3
34185eae:	d001      	beq.n	34185eb4 <RCCEx_GetOTGPHYCLKFreq+0x60>
34185eb0:	2000      	movs	r0, #0
34185eb2:	bd10      	pop	{r4, pc}
34185eb4:	4b1e      	ldr	r3, [pc, #120]	@ (34185f30 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185eb6:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185eba:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185ebe:	d0eb      	beq.n	34185e98 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185ec0:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185ec4:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185ec8:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185ecc:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185ed0:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185ed4:	f100 0401 	add.w	r4, r0, #1
34185ed8:	d024      	beq.n	34185f24 <RCCEx_GetOTGPHYCLKFreq+0xd0>
34185eda:	d81b      	bhi.n	34185f14 <RCCEx_GetOTGPHYCLKFreq+0xc0>
34185edc:	b1ab      	cbz	r3, 34185f0a <RCCEx_GetOTGPHYCLKFreq+0xb6>
34185ede:	f7ff fbfd 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34185ee2:	fbb0 f0f4 	udiv	r0, r0, r4
34185ee6:	bd10      	pop	{r4, pc}
34185ee8:	4b11      	ldr	r3, [pc, #68]	@ (34185f30 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185eea:	6858      	ldr	r0, [r3, #4]
34185eec:	f010 0010 	ands.w	r0, r0, #16
34185ef0:	d0d2      	beq.n	34185e98 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185ef2:	6d5b      	ldr	r3, [r3, #84]	@ 0x54
34185ef4:	065b      	lsls	r3, r3, #25
34185ef6:	d4ce      	bmi.n	34185e96 <RCCEx_GetOTGPHYCLKFreq+0x42>
34185ef8:	4812      	ldr	r0, [pc, #72]	@ (34185f44 <RCCEx_GetOTGPHYCLKFreq+0xf0>)
34185efa:	bd10      	pop	{r4, pc}
34185efc:	4b12      	ldr	r3, [pc, #72]	@ (34185f48 <RCCEx_GetOTGPHYCLKFreq+0xf4>)
34185efe:	4298      	cmp	r0, r3
34185f00:	d1d6      	bne.n	34185eb0 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185f02:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185f06:	f7ff be17 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185f0a:	f7ff fb2d 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34185f0e:	fbb0 f0f4 	udiv	r0, r0, r4
34185f12:	bd10      	pop	{r4, pc}
34185f14:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185f18:	d1ca      	bne.n	34185eb0 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185f1a:	f7ff fd53 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34185f1e:	fbb0 f0f4 	udiv	r0, r0, r4
34185f22:	bd10      	pop	{r4, pc}
34185f24:	f7ff fc94 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34185f28:	fbb0 f0f4 	udiv	r0, r0, r4
34185f2c:	bd10      	pop	{r4, pc}
34185f2e:	bf00      	nop
34185f30:	56028000 	.word	0x56028000
34185f34:	03020c14 	.word	0x03020c14
34185f38:	03010c14 	.word	0x03010c14
34185f3c:	016e3600 	.word	0x016e3600
34185f40:	03030c14 	.word	0x03030c14
34185f44:	02dc6c00 	.word	0x02dc6c00
34185f48:	03011414 	.word	0x03011414

34185f4c <RCCEx_GetUSARTCLKFreq>:
34185f4c:	2307      	movs	r3, #7
34185f4e:	4a86      	ldr	r2, [pc, #536]	@ (34186168 <RCCEx_GetUSARTCLKFreq+0x21c>)
34185f50:	b510      	push	{r4, lr}
34185f52:	b2c4      	uxtb	r4, r0
34185f54:	58a4      	ldr	r4, [r4, r2]
34185f56:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185f5a:	4093      	lsls	r3, r2
34185f5c:	4023      	ands	r3, r4
34185f5e:	4983      	ldr	r1, [pc, #524]	@ (3418616c <RCCEx_GetUSARTCLKFreq+0x220>)
34185f60:	40d3      	lsrs	r3, r2
34185f62:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185f66:	4288      	cmp	r0, r1
34185f68:	d063      	beq.n	34186032 <RCCEx_GetUSARTCLKFreq+0xe6>
34185f6a:	d91a      	bls.n	34185fa2 <RCCEx_GetUSARTCLKFreq+0x56>
34185f6c:	4b80      	ldr	r3, [pc, #512]	@ (34186170 <RCCEx_GetUSARTCLKFreq+0x224>)
34185f6e:	4298      	cmp	r0, r3
34185f70:	f000 8094 	beq.w	3418609c <RCCEx_GetUSARTCLKFreq+0x150>
34185f74:	d834      	bhi.n	34185fe0 <RCCEx_GetUSARTCLKFreq+0x94>
34185f76:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f7a:	4298      	cmp	r0, r3
34185f7c:	d06e      	beq.n	3418605c <RCCEx_GetUSARTCLKFreq+0x110>
34185f7e:	d863      	bhi.n	34186048 <RCCEx_GetUSARTCLKFreq+0xfc>
34185f80:	f5a3 437b 	sub.w	r3, r3, #64256	@ 0xfb00
34185f84:	3bfc      	subs	r3, #252	@ 0xfc
34185f86:	4298      	cmp	r0, r3
34185f88:	f000 80a4 	beq.w	341860d4 <RCCEx_GetUSARTCLKFreq+0x188>
34185f8c:	f200 809a 	bhi.w	341860c4 <RCCEx_GetUSARTCLKFreq+0x178>
34185f90:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185f94:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185f98:	4298      	cmp	r0, r3
34185f9a:	f000 809b 	beq.w	341860d4 <RCCEx_GetUSARTCLKFreq+0x188>
34185f9e:	2000      	movs	r0, #0
34185fa0:	bd10      	pop	{r4, pc}
34185fa2:	4b74      	ldr	r3, [pc, #464]	@ (34186174 <RCCEx_GetUSARTCLKFreq+0x228>)
34185fa4:	4298      	cmp	r0, r3
34185fa6:	f000 8081 	beq.w	341860ac <RCCEx_GetUSARTCLKFreq+0x160>
34185faa:	d833      	bhi.n	34186014 <RCCEx_GetUSARTCLKFreq+0xc8>
34185fac:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185fb0:	4298      	cmp	r0, r3
34185fb2:	d07b      	beq.n	341860ac <RCCEx_GetUSARTCLKFreq+0x160>
34185fb4:	f200 80a9 	bhi.w	3418610a <RCCEx_GetUSARTCLKFreq+0x1be>
34185fb8:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185fbc:	4298      	cmp	r0, r3
34185fbe:	d075      	beq.n	341860ac <RCCEx_GetUSARTCLKFreq+0x160>
34185fc0:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185fc4:	4298      	cmp	r0, r3
34185fc6:	d1ea      	bne.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
34185fc8:	f7fd fa4a 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34185fcc:	4b6a      	ldr	r3, [pc, #424]	@ (34186178 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185fce:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185fd0:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185fd2:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185fd6:	f003 0307 	and.w	r3, r3, #7
34185fda:	40d0      	lsrs	r0, r2
34185fdc:	40d8      	lsrs	r0, r3
34185fde:	bd10      	pop	{r4, pc}
34185fe0:	4b66      	ldr	r3, [pc, #408]	@ (3418617c <RCCEx_GetUSARTCLKFreq+0x230>)
34185fe2:	4298      	cmp	r0, r3
34185fe4:	d00b      	beq.n	34185ffe <RCCEx_GetUSARTCLKFreq+0xb2>
34185fe6:	d94e      	bls.n	34186086 <RCCEx_GetUSARTCLKFreq+0x13a>
34185fe8:	4b65      	ldr	r3, [pc, #404]	@ (34186180 <RCCEx_GetUSARTCLKFreq+0x234>)
34185fea:	4298      	cmp	r0, r3
34185fec:	d007      	beq.n	34185ffe <RCCEx_GetUSARTCLKFreq+0xb2>
34185fee:	f200 80ac 	bhi.w	3418614a <RCCEx_GetUSARTCLKFreq+0x1fe>
34185ff2:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185ff6:	f020 0004 	bic.w	r0, r0, #4
34185ffa:	4298      	cmp	r0, r3
34185ffc:	d1cf      	bne.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
34185ffe:	4b5e      	ldr	r3, [pc, #376]	@ (34186178 <RCCEx_GetUSARTCLKFreq+0x22c>)
34186000:	6858      	ldr	r0, [r3, #4]
34186002:	f010 0008 	ands.w	r0, r0, #8
34186006:	d0cb      	beq.n	34185fa0 <RCCEx_GetUSARTCLKFreq+0x54>
34186008:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
3418600a:	485e      	ldr	r0, [pc, #376]	@ (34186184 <RCCEx_GetUSARTCLKFreq+0x238>)
3418600c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186010:	40d8      	lsrs	r0, r3
34186012:	bd10      	pop	{r4, pc}
34186014:	4b5c      	ldr	r3, [pc, #368]	@ (34186188 <RCCEx_GetUSARTCLKFreq+0x23c>)
34186016:	4298      	cmp	r0, r3
34186018:	d031      	beq.n	3418607e <RCCEx_GetUSARTCLKFreq+0x132>
3418601a:	d925      	bls.n	34186068 <RCCEx_GetUSARTCLKFreq+0x11c>
3418601c:	4b5b      	ldr	r3, [pc, #364]	@ (3418618c <RCCEx_GetUSARTCLKFreq+0x240>)
3418601e:	4298      	cmp	r0, r3
34186020:	d007      	beq.n	34186032 <RCCEx_GetUSARTCLKFreq+0xe6>
34186022:	f200 8085 	bhi.w	34186130 <RCCEx_GetUSARTCLKFreq+0x1e4>
34186026:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
3418602a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418602e:	4298      	cmp	r0, r3
34186030:	d1b5      	bne.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
34186032:	4b51      	ldr	r3, [pc, #324]	@ (34186178 <RCCEx_GetUSARTCLKFreq+0x22c>)
34186034:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186038:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
3418603c:	d0b0      	beq.n	34185fa0 <RCCEx_GetUSARTCLKFreq+0x54>
3418603e:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34186042:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34186046:	e050      	b.n	341860ea <RCCEx_GetUSARTCLKFreq+0x19e>
34186048:	4b51      	ldr	r3, [pc, #324]	@ (34186190 <RCCEx_GetUSARTCLKFreq+0x244>)
3418604a:	4298      	cmp	r0, r3
3418604c:	d006      	beq.n	3418605c <RCCEx_GetUSARTCLKFreq+0x110>
3418604e:	d874      	bhi.n	3418613a <RCCEx_GetUSARTCLKFreq+0x1ee>
34186050:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34186054:	f020 0004 	bic.w	r0, r0, #4
34186058:	4298      	cmp	r0, r3
3418605a:	d1a0      	bne.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
3418605c:	4b46      	ldr	r3, [pc, #280]	@ (34186178 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418605e:	6858      	ldr	r0, [r3, #4]
34186060:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186064:	03c0      	lsls	r0, r0, #15
34186066:	bd10      	pop	{r4, pc}
34186068:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
3418606c:	4298      	cmp	r0, r3
3418606e:	d006      	beq.n	3418607e <RCCEx_GetUSARTCLKFreq+0x132>
34186070:	d870      	bhi.n	34186154 <RCCEx_GetUSARTCLKFreq+0x208>
34186072:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34186076:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418607a:	4298      	cmp	r0, r3
3418607c:	d18f      	bne.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
3418607e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186082:	f7ff bd59 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186086:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
3418608a:	4298      	cmp	r0, r3
3418608c:	d006      	beq.n	3418609c <RCCEx_GetUSARTCLKFreq+0x150>
3418608e:	d858      	bhi.n	34186142 <RCCEx_GetUSARTCLKFreq+0x1f6>
34186090:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34186094:	f020 0004 	bic.w	r0, r0, #4
34186098:	4298      	cmp	r0, r3
3418609a:	d180      	bne.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
3418609c:	4b36      	ldr	r3, [pc, #216]	@ (34186178 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418609e:	6858      	ldr	r0, [r3, #4]
341860a0:	f010 0004 	ands.w	r0, r0, #4
341860a4:	f43f af7c 	beq.w	34185fa0 <RCCEx_GetUSARTCLKFreq+0x54>
341860a8:	483a      	ldr	r0, [pc, #232]	@ (34186194 <RCCEx_GetUSARTCLKFreq+0x248>)
341860aa:	bd10      	pop	{r4, pc}
341860ac:	f7fd f9d8 	bl	34183460 <HAL_RCC_GetSysClockFreq>
341860b0:	4b31      	ldr	r3, [pc, #196]	@ (34186178 <RCCEx_GetUSARTCLKFreq+0x22c>)
341860b2:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341860b4:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341860b6:	f3c2 5202 	ubfx	r2, r2, #20, #3
341860ba:	f3c3 1302 	ubfx	r3, r3, #4, #3
341860be:	40d0      	lsrs	r0, r2
341860c0:	40d8      	lsrs	r0, r3
341860c2:	bd10      	pop	{r4, pc}
341860c4:	4b34      	ldr	r3, [pc, #208]	@ (34186198 <RCCEx_GetUSARTCLKFreq+0x24c>)
341860c6:	4298      	cmp	r0, r3
341860c8:	d004      	beq.n	341860d4 <RCCEx_GetUSARTCLKFreq+0x188>
341860ca:	f503 6340 	add.w	r3, r3, #3072	@ 0xc00
341860ce:	4298      	cmp	r0, r3
341860d0:	f47f af65 	bne.w	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
341860d4:	4b28      	ldr	r3, [pc, #160]	@ (34186178 <RCCEx_GetUSARTCLKFreq+0x22c>)
341860d6:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341860da:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
341860de:	f43f af5f 	beq.w	34185fa0 <RCCEx_GetUSARTCLKFreq+0x54>
341860e2:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
341860e6:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
341860ea:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341860ee:	f3c0 4007 	ubfx	r0, r0, #16, #8
341860f2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341860f6:	f100 0401 	add.w	r4, r0, #1
341860fa:	d02f      	beq.n	3418615c <RCCEx_GetUSARTCLKFreq+0x210>
341860fc:	d80f      	bhi.n	3418611e <RCCEx_GetUSARTCLKFreq+0x1d2>
341860fe:	b14b      	cbz	r3, 34186114 <RCCEx_GetUSARTCLKFreq+0x1c8>
34186100:	f7ff faec 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34186104:	fbb0 f0f4 	udiv	r0, r0, r4
34186108:	bd10      	pop	{r4, pc}
3418610a:	4b24      	ldr	r3, [pc, #144]	@ (3418619c <RCCEx_GetUSARTCLKFreq+0x250>)
3418610c:	4298      	cmp	r0, r3
3418610e:	f43f af5b 	beq.w	34185fc8 <RCCEx_GetUSARTCLKFreq+0x7c>
34186112:	e744      	b.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
34186114:	f7ff fa28 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34186118:	fbb0 f0f4 	udiv	r0, r0, r4
3418611c:	bd10      	pop	{r4, pc}
3418611e:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186122:	f47f af3c 	bne.w	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
34186126:	f7ff fc4d 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
3418612a:	fbb0 f0f4 	udiv	r0, r0, r4
3418612e:	bd10      	pop	{r4, pc}
34186130:	4b1b      	ldr	r3, [pc, #108]	@ (341861a0 <RCCEx_GetUSARTCLKFreq+0x254>)
34186132:	4298      	cmp	r0, r3
34186134:	f43f af7d 	beq.w	34186032 <RCCEx_GetUSARTCLKFreq+0xe6>
34186138:	e731      	b.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
3418613a:	4b1a      	ldr	r3, [pc, #104]	@ (341861a4 <RCCEx_GetUSARTCLKFreq+0x258>)
3418613c:	4298      	cmp	r0, r3
3418613e:	d08d      	beq.n	3418605c <RCCEx_GetUSARTCLKFreq+0x110>
34186140:	e72d      	b.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
34186142:	4b19      	ldr	r3, [pc, #100]	@ (341861a8 <RCCEx_GetUSARTCLKFreq+0x25c>)
34186144:	4298      	cmp	r0, r3
34186146:	d0a9      	beq.n	3418609c <RCCEx_GetUSARTCLKFreq+0x150>
34186148:	e729      	b.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
3418614a:	4b18      	ldr	r3, [pc, #96]	@ (341861ac <RCCEx_GetUSARTCLKFreq+0x260>)
3418614c:	4298      	cmp	r0, r3
3418614e:	f43f af56 	beq.w	34185ffe <RCCEx_GetUSARTCLKFreq+0xb2>
34186152:	e724      	b.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
34186154:	4b16      	ldr	r3, [pc, #88]	@ (341861b0 <RCCEx_GetUSARTCLKFreq+0x264>)
34186156:	4298      	cmp	r0, r3
34186158:	d091      	beq.n	3418607e <RCCEx_GetUSARTCLKFreq+0x132>
3418615a:	e720      	b.n	34185f9e <RCCEx_GetUSARTCLKFreq+0x52>
3418615c:	f7ff fb78 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34186160:	fbb0 f0f4 	udiv	r0, r0, r4
34186164:	bd10      	pop	{r4, pc}
34186166:	bf00      	nop
34186168:	56028144 	.word	0x56028144
3418616c:	07021430 	.word	0x07021430
34186170:	07050030 	.word	0x07050030
34186174:	07001430 	.word	0x07001430
34186178:	56028000 	.word	0x56028000
3418617c:	07060030 	.word	0x07060030
34186180:	07060830 	.word	0x07060830
34186184:	03d09000 	.word	0x03d09000
34186188:	07011430 	.word	0x07011430
3418618c:	07020434 	.word	0x07020434
34186190:	07040830 	.word	0x07040830
34186194:	003d0900 	.word	0x003d0900
34186198:	07030830 	.word	0x07030830
3418619c:	07000830 	.word	0x07000830
341861a0:	07020830 	.word	0x07020830
341861a4:	07041430 	.word	0x07041430
341861a8:	07051430 	.word	0x07051430
341861ac:	07061430 	.word	0x07061430
341861b0:	07010830 	.word	0x07010830

341861b4 <RCCEx_GetUARTCLKFreq>:
341861b4:	2307      	movs	r3, #7
341861b6:	4a88      	ldr	r2, [pc, #544]	@ (341863d8 <RCCEx_GetUARTCLKFreq+0x224>)
341861b8:	b510      	push	{r4, lr}
341861ba:	b2c4      	uxtb	r4, r0
341861bc:	58a4      	ldr	r4, [r4, r2]
341861be:	f3c0 2204 	ubfx	r2, r0, #8, #5
341861c2:	4093      	lsls	r3, r2
341861c4:	4023      	ands	r3, r4
341861c6:	4985      	ldr	r1, [pc, #532]	@ (341863dc <RCCEx_GetUARTCLKFreq+0x228>)
341861c8:	40d3      	lsrs	r3, r2
341861ca:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341861ce:	4288      	cmp	r0, r1
341861d0:	d073      	beq.n	341862ba <RCCEx_GetUARTCLKFreq+0x106>
341861d2:	d926      	bls.n	34186222 <RCCEx_GetUARTCLKFreq+0x6e>
341861d4:	4b82      	ldr	r3, [pc, #520]	@ (341863e0 <RCCEx_GetUARTCLKFreq+0x22c>)
341861d6:	4298      	cmp	r0, r3
341861d8:	f000 80b5 	beq.w	34186346 <RCCEx_GetUARTCLKFreq+0x192>
341861dc:	d83f      	bhi.n	3418625e <RCCEx_GetUARTCLKFreq+0xaa>
341861de:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341861e2:	4298      	cmp	r0, r3
341861e4:	f000 80c2 	beq.w	3418636c <RCCEx_GetUARTCLKFreq+0x1b8>
341861e8:	f200 80b4 	bhi.w	34186354 <RCCEx_GetUARTCLKFreq+0x1a0>
341861ec:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
341861f0:	3b04      	subs	r3, #4
341861f2:	4298      	cmp	r0, r3
341861f4:	d00a      	beq.n	3418620c <RCCEx_GetUARTCLKFreq+0x58>
341861f6:	f200 80bf 	bhi.w	34186378 <RCCEx_GetUARTCLKFreq+0x1c4>
341861fa:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
341861fe:	4298      	cmp	r0, r3
34186200:	d004      	beq.n	3418620c <RCCEx_GetUARTCLKFreq+0x58>
34186202:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34186206:	4298      	cmp	r0, r3
34186208:	f040 80bc 	bne.w	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
3418620c:	4b75      	ldr	r3, [pc, #468]	@ (341863e4 <RCCEx_GetUARTCLKFreq+0x230>)
3418620e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186212:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
34186216:	d021      	beq.n	3418625c <RCCEx_GetUARTCLKFreq+0xa8>
34186218:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
3418621c:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
34186220:	e055      	b.n	341862ce <RCCEx_GetUARTCLKFreq+0x11a>
34186222:	4b71      	ldr	r3, [pc, #452]	@ (341863e8 <RCCEx_GetUARTCLKFreq+0x234>)
34186224:	4298      	cmp	r0, r3
34186226:	d00e      	beq.n	34186246 <RCCEx_GetUARTCLKFreq+0x92>
34186228:	d836      	bhi.n	34186298 <RCCEx_GetUARTCLKFreq+0xe4>
3418622a:	4b70      	ldr	r3, [pc, #448]	@ (341863ec <RCCEx_GetUARTCLKFreq+0x238>)
3418622c:	4298      	cmp	r0, r3
3418622e:	d05f      	beq.n	341862f0 <RCCEx_GetUARTCLKFreq+0x13c>
34186230:	f603 73fc 	addw	r3, r3, #4092	@ 0xffc
34186234:	f420 6200 	bic.w	r2, r0, #2048	@ 0x800
34186238:	429a      	cmp	r2, r3
3418623a:	d004      	beq.n	34186246 <RCCEx_GetUARTCLKFreq+0x92>
3418623c:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34186240:	4298      	cmp	r0, r3
34186242:	f040 809f 	bne.w	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
34186246:	f7fd f90b 	bl	34183460 <HAL_RCC_GetSysClockFreq>
3418624a:	4b66      	ldr	r3, [pc, #408]	@ (341863e4 <RCCEx_GetUARTCLKFreq+0x230>)
3418624c:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418624e:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186250:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186254:	f003 0307 	and.w	r3, r3, #7
34186258:	40d0      	lsrs	r0, r2
3418625a:	40d8      	lsrs	r0, r3
3418625c:	bd10      	pop	{r4, pc}
3418625e:	4b64      	ldr	r3, [pc, #400]	@ (341863f0 <RCCEx_GetUARTCLKFreq+0x23c>)
34186260:	4298      	cmp	r0, r3
34186262:	d00e      	beq.n	34186282 <RCCEx_GetUARTCLKFreq+0xce>
34186264:	d961      	bls.n	3418632a <RCCEx_GetUARTCLKFreq+0x176>
34186266:	4b63      	ldr	r3, [pc, #396]	@ (341863f4 <RCCEx_GetUARTCLKFreq+0x240>)
34186268:	4298      	cmp	r0, r3
3418626a:	d00a      	beq.n	34186282 <RCCEx_GetUARTCLKFreq+0xce>
3418626c:	f200 8099 	bhi.w	341863a2 <RCCEx_GetUARTCLKFreq+0x1ee>
34186270:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186274:	4298      	cmp	r0, r3
34186276:	d004      	beq.n	34186282 <RCCEx_GetUARTCLKFreq+0xce>
34186278:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418627c:	4298      	cmp	r0, r3
3418627e:	f040 8081 	bne.w	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
34186282:	4b58      	ldr	r3, [pc, #352]	@ (341863e4 <RCCEx_GetUARTCLKFreq+0x230>)
34186284:	6858      	ldr	r0, [r3, #4]
34186286:	f010 0008 	ands.w	r0, r0, #8
3418628a:	d0e7      	beq.n	3418625c <RCCEx_GetUARTCLKFreq+0xa8>
3418628c:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
3418628e:	485a      	ldr	r0, [pc, #360]	@ (341863f8 <RCCEx_GetUARTCLKFreq+0x244>)
34186290:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186294:	40d8      	lsrs	r0, r3
34186296:	bd10      	pop	{r4, pc}
34186298:	4b58      	ldr	r3, [pc, #352]	@ (341863fc <RCCEx_GetUARTCLKFreq+0x248>)
3418629a:	4298      	cmp	r0, r3
3418629c:	d041      	beq.n	34186322 <RCCEx_GetUARTCLKFreq+0x16e>
3418629e:	d933      	bls.n	34186308 <RCCEx_GetUARTCLKFreq+0x154>
341862a0:	4b57      	ldr	r3, [pc, #348]	@ (34186400 <RCCEx_GetUARTCLKFreq+0x24c>)
341862a2:	4298      	cmp	r0, r3
341862a4:	d009      	beq.n	341862ba <RCCEx_GetUARTCLKFreq+0x106>
341862a6:	f200 8085 	bhi.w	341863b4 <RCCEx_GetUARTCLKFreq+0x200>
341862aa:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
341862ae:	4298      	cmp	r0, r3
341862b0:	d003      	beq.n	341862ba <RCCEx_GetUARTCLKFreq+0x106>
341862b2:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
341862b6:	4298      	cmp	r0, r3
341862b8:	d164      	bne.n	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
341862ba:	4b4a      	ldr	r3, [pc, #296]	@ (341863e4 <RCCEx_GetUARTCLKFreq+0x230>)
341862bc:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341862c0:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
341862c4:	d0ca      	beq.n	3418625c <RCCEx_GetUARTCLKFreq+0xa8>
341862c6:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
341862ca:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
341862ce:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341862d2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341862d6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341862da:	f100 0401 	add.w	r4, r0, #1
341862de:	d076      	beq.n	341863ce <RCCEx_GetUARTCLKFreq+0x21a>
341862e0:	d857      	bhi.n	34186392 <RCCEx_GetUARTCLKFreq+0x1de>
341862e2:	2b00      	cmp	r3, #0
341862e4:	d050      	beq.n	34186388 <RCCEx_GetUARTCLKFreq+0x1d4>
341862e6:	f7ff f9f9 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
341862ea:	fbb0 f0f4 	udiv	r0, r0, r4
341862ee:	bd10      	pop	{r4, pc}
341862f0:	f7fd f8b6 	bl	34183460 <HAL_RCC_GetSysClockFreq>
341862f4:	4b3b      	ldr	r3, [pc, #236]	@ (341863e4 <RCCEx_GetUARTCLKFreq+0x230>)
341862f6:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341862f8:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341862fa:	f3c2 5202 	ubfx	r2, r2, #20, #3
341862fe:	f3c3 1302 	ubfx	r3, r3, #4, #3
34186302:	40d0      	lsrs	r0, r2
34186304:	40d8      	lsrs	r0, r3
34186306:	bd10      	pop	{r4, pc}
34186308:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
3418630c:	4298      	cmp	r0, r3
3418630e:	d008      	beq.n	34186322 <RCCEx_GetUARTCLKFreq+0x16e>
34186310:	d84c      	bhi.n	341863ac <RCCEx_GetUARTCLKFreq+0x1f8>
34186312:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34186316:	4298      	cmp	r0, r3
34186318:	d003      	beq.n	34186322 <RCCEx_GetUARTCLKFreq+0x16e>
3418631a:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
3418631e:	4298      	cmp	r0, r3
34186320:	d130      	bne.n	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
34186322:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186326:	f7ff bc07 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418632a:	f5a3 4368 	sub.w	r3, r3, #59392	@ 0xe800
3418632e:	3b04      	subs	r3, #4
34186330:	4298      	cmp	r0, r3
34186332:	d008      	beq.n	34186346 <RCCEx_GetUARTCLKFreq+0x192>
34186334:	d847      	bhi.n	341863c6 <RCCEx_GetUARTCLKFreq+0x212>
34186336:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
3418633a:	4298      	cmp	r0, r3
3418633c:	d003      	beq.n	34186346 <RCCEx_GetUARTCLKFreq+0x192>
3418633e:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186342:	4298      	cmp	r0, r3
34186344:	d11e      	bne.n	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
34186346:	4b27      	ldr	r3, [pc, #156]	@ (341863e4 <RCCEx_GetUARTCLKFreq+0x230>)
34186348:	6858      	ldr	r0, [r3, #4]
3418634a:	f010 0004 	ands.w	r0, r0, #4
3418634e:	d085      	beq.n	3418625c <RCCEx_GetUARTCLKFreq+0xa8>
34186350:	482c      	ldr	r0, [pc, #176]	@ (34186404 <RCCEx_GetUARTCLKFreq+0x250>)
34186352:	bd10      	pop	{r4, pc}
34186354:	4b2c      	ldr	r3, [pc, #176]	@ (34186408 <RCCEx_GetUARTCLKFreq+0x254>)
34186356:	4298      	cmp	r0, r3
34186358:	d008      	beq.n	3418636c <RCCEx_GetUARTCLKFreq+0x1b8>
3418635a:	d830      	bhi.n	341863be <RCCEx_GetUARTCLKFreq+0x20a>
3418635c:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186360:	4298      	cmp	r0, r3
34186362:	d003      	beq.n	3418636c <RCCEx_GetUARTCLKFreq+0x1b8>
34186364:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186368:	4298      	cmp	r0, r3
3418636a:	d10b      	bne.n	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
3418636c:	4b1d      	ldr	r3, [pc, #116]	@ (341863e4 <RCCEx_GetUARTCLKFreq+0x230>)
3418636e:	6858      	ldr	r0, [r3, #4]
34186370:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186374:	03c0      	lsls	r0, r0, #15
34186376:	bd10      	pop	{r4, pc}
34186378:	4b24      	ldr	r3, [pc, #144]	@ (3418640c <RCCEx_GetUARTCLKFreq+0x258>)
3418637a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418637e:	4298      	cmp	r0, r3
34186380:	f43f af44 	beq.w	3418620c <RCCEx_GetUARTCLKFreq+0x58>
34186384:	2000      	movs	r0, #0
34186386:	bd10      	pop	{r4, pc}
34186388:	f7ff f8ee 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
3418638c:	fbb0 f0f4 	udiv	r0, r0, r4
34186390:	bd10      	pop	{r4, pc}
34186392:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186396:	d1f5      	bne.n	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
34186398:	f7ff fb14 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
3418639c:	fbb0 f0f4 	udiv	r0, r0, r4
341863a0:	bd10      	pop	{r4, pc}
341863a2:	4b1b      	ldr	r3, [pc, #108]	@ (34186410 <RCCEx_GetUARTCLKFreq+0x25c>)
341863a4:	4298      	cmp	r0, r3
341863a6:	f43f af6c 	beq.w	34186282 <RCCEx_GetUARTCLKFreq+0xce>
341863aa:	e7eb      	b.n	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
341863ac:	4b19      	ldr	r3, [pc, #100]	@ (34186414 <RCCEx_GetUARTCLKFreq+0x260>)
341863ae:	4298      	cmp	r0, r3
341863b0:	d0b7      	beq.n	34186322 <RCCEx_GetUARTCLKFreq+0x16e>
341863b2:	e7e7      	b.n	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
341863b4:	4b18      	ldr	r3, [pc, #96]	@ (34186418 <RCCEx_GetUARTCLKFreq+0x264>)
341863b6:	4298      	cmp	r0, r3
341863b8:	f43f af7f 	beq.w	341862ba <RCCEx_GetUARTCLKFreq+0x106>
341863bc:	e7e2      	b.n	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
341863be:	4b17      	ldr	r3, [pc, #92]	@ (3418641c <RCCEx_GetUARTCLKFreq+0x268>)
341863c0:	4298      	cmp	r0, r3
341863c2:	d0d3      	beq.n	3418636c <RCCEx_GetUARTCLKFreq+0x1b8>
341863c4:	e7de      	b.n	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
341863c6:	4b16      	ldr	r3, [pc, #88]	@ (34186420 <RCCEx_GetUARTCLKFreq+0x26c>)
341863c8:	4298      	cmp	r0, r3
341863ca:	d0bc      	beq.n	34186346 <RCCEx_GetUARTCLKFreq+0x192>
341863cc:	e7da      	b.n	34186384 <RCCEx_GetUARTCLKFreq+0x1d0>
341863ce:	f7ff fa3f 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
341863d2:	fbb0 f0f4 	udiv	r0, r0, r4
341863d6:	bd10      	pop	{r4, pc}
341863d8:	56028144 	.word	0x56028144
341863dc:	07021c30 	.word	0x07021c30
341863e0:	07050034 	.word	0x07050034
341863e4:	56028000 	.word	0x56028000
341863e8:	07001c30 	.word	0x07001c30
341863ec:	07000034 	.word	0x07000034
341863f0:	07060034 	.word	0x07060034
341863f4:	07061830 	.word	0x07061830
341863f8:	03d09000 	.word	0x03d09000
341863fc:	07011c30 	.word	0x07011c30
34186400:	07021030 	.word	0x07021030
34186404:	003d0900 	.word	0x003d0900
34186408:	07041830 	.word	0x07041830
3418640c:	07031830 	.word	0x07031830
34186410:	07061c30 	.word	0x07061c30
34186414:	07011830 	.word	0x07011830
34186418:	07021830 	.word	0x07021830
3418641c:	07041c30 	.word	0x07041c30
34186420:	07051c30 	.word	0x07051c30

34186424 <RCCEx_GetSPICLKFreq>:
34186424:	b538      	push	{r3, r4, r5, lr}
34186426:	2307      	movs	r3, #7
34186428:	4ca1      	ldr	r4, [pc, #644]	@ (341866b0 <RCCEx_GetSPICLKFreq+0x28c>)
3418642a:	f3c0 2204 	ubfx	r2, r0, #8, #5
3418642e:	f8d4 5164 	ldr.w	r5, [r4, #356]	@ 0x164
34186432:	4093      	lsls	r3, r2
34186434:	402b      	ands	r3, r5
34186436:	499f      	ldr	r1, [pc, #636]	@ (341866b4 <RCCEx_GetSPICLKFreq+0x290>)
34186438:	40d3      	lsrs	r3, r2
3418643a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418643e:	4288      	cmp	r0, r1
34186440:	d060      	beq.n	34186504 <RCCEx_GetSPICLKFreq+0xe0>
34186442:	d81f      	bhi.n	34186484 <RCCEx_GetSPICLKFreq+0x60>
34186444:	4b9c      	ldr	r3, [pc, #624]	@ (341866b8 <RCCEx_GetSPICLKFreq+0x294>)
34186446:	4298      	cmp	r0, r3
34186448:	f000 80a2 	beq.w	34186590 <RCCEx_GetSPICLKFreq+0x16c>
3418644c:	d97d      	bls.n	3418654a <RCCEx_GetSPICLKFreq+0x126>
3418644e:	4b9b      	ldr	r3, [pc, #620]	@ (341866bc <RCCEx_GetSPICLKFreq+0x298>)
34186450:	4298      	cmp	r0, r3
34186452:	f000 80bd 	beq.w	341865d0 <RCCEx_GetSPICLKFreq+0x1ac>
34186456:	d860      	bhi.n	3418651a <RCCEx_GetSPICLKFreq+0xf6>
34186458:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
3418645c:	4298      	cmp	r0, r3
3418645e:	d00d      	beq.n	3418647c <RCCEx_GetSPICLKFreq+0x58>
34186460:	f240 8101 	bls.w	34186666 <RCCEx_GetSPICLKFreq+0x242>
34186464:	4b96      	ldr	r3, [pc, #600]	@ (341866c0 <RCCEx_GetSPICLKFreq+0x29c>)
34186466:	4298      	cmp	r0, r3
34186468:	d008      	beq.n	3418647c <RCCEx_GetSPICLKFreq+0x58>
3418646a:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
3418646e:	4298      	cmp	r0, r3
34186470:	f000 80ae 	beq.w	341865d0 <RCCEx_GetSPICLKFreq+0x1ac>
34186474:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34186478:	4298      	cmp	r0, r3
3418647a:	d137      	bne.n	341864ec <RCCEx_GetSPICLKFreq+0xc8>
3418647c:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186480:	f7ff bb5a 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186484:	4b8f      	ldr	r3, [pc, #572]	@ (341866c4 <RCCEx_GetSPICLKFreq+0x2a0>)
34186486:	4298      	cmp	r0, r3
34186488:	f000 8097 	beq.w	341865ba <RCCEx_GetSPICLKFreq+0x196>
3418648c:	d81e      	bhi.n	341864cc <RCCEx_GetSPICLKFreq+0xa8>
3418648e:	f5a3 33fa 	sub.w	r3, r3, #128000	@ 0x1f400
34186492:	4298      	cmp	r0, r3
34186494:	d036      	beq.n	34186504 <RCCEx_GetSPICLKFreq+0xe0>
34186496:	d92b      	bls.n	341864f0 <RCCEx_GetSPICLKFreq+0xcc>
34186498:	4b8b      	ldr	r3, [pc, #556]	@ (341866c8 <RCCEx_GetSPICLKFreq+0x2a4>)
3418649a:	4298      	cmp	r0, r3
3418649c:	d00f      	beq.n	341864be <RCCEx_GetSPICLKFreq+0x9a>
3418649e:	f200 80d5 	bhi.w	3418664c <RCCEx_GetSPICLKFreq+0x228>
341864a2:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341864a6:	4298      	cmp	r0, r3
341864a8:	d009      	beq.n	341864be <RCCEx_GetSPICLKFreq+0x9a>
341864aa:	f200 80fc 	bhi.w	341866a6 <RCCEx_GetSPICLKFreq+0x282>
341864ae:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341864b2:	4298      	cmp	r0, r3
341864b4:	d003      	beq.n	341864be <RCCEx_GetSPICLKFreq+0x9a>
341864b6:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341864ba:	4298      	cmp	r0, r3
341864bc:	d116      	bne.n	341864ec <RCCEx_GetSPICLKFreq+0xc8>
341864be:	4b7c      	ldr	r3, [pc, #496]	@ (341866b0 <RCCEx_GetSPICLKFreq+0x28c>)
341864c0:	6858      	ldr	r0, [r3, #4]
341864c2:	f010 0004 	ands.w	r0, r0, #4
341864c6:	d000      	beq.n	341864ca <RCCEx_GetSPICLKFreq+0xa6>
341864c8:	4880      	ldr	r0, [pc, #512]	@ (341866cc <RCCEx_GetSPICLKFreq+0x2a8>)
341864ca:	bd38      	pop	{r3, r4, r5, pc}
341864cc:	4b80      	ldr	r3, [pc, #512]	@ (341866d0 <RCCEx_GetSPICLKFreq+0x2ac>)
341864ce:	4298      	cmp	r0, r3
341864d0:	d034      	beq.n	3418653c <RCCEx_GetSPICLKFreq+0x118>
341864d2:	d830      	bhi.n	34186536 <RCCEx_GetSPICLKFreq+0x112>
341864d4:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341864d8:	4298      	cmp	r0, r3
341864da:	f000 80ac 	beq.w	34186636 <RCCEx_GetSPICLKFreq+0x212>
341864de:	d962      	bls.n	341865a6 <RCCEx_GetSPICLKFreq+0x182>
341864e0:	4b7c      	ldr	r3, [pc, #496]	@ (341866d4 <RCCEx_GetSPICLKFreq+0x2b0>)
341864e2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341864e6:	4298      	cmp	r0, r3
341864e8:	f000 80a5 	beq.w	34186636 <RCCEx_GetSPICLKFreq+0x212>
341864ec:	2000      	movs	r0, #0
341864ee:	bd38      	pop	{r3, r4, r5, pc}
341864f0:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341864f4:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341864f8:	429a      	cmp	r2, r3
341864fa:	d03f      	beq.n	3418657c <RCCEx_GetSPICLKFreq+0x158>
341864fc:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34186500:	4298      	cmp	r0, r3
34186502:	d1f3      	bne.n	341864ec <RCCEx_GetSPICLKFreq+0xc8>
34186504:	4b6a      	ldr	r3, [pc, #424]	@ (341866b0 <RCCEx_GetSPICLKFreq+0x28c>)
34186506:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418650a:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
3418650e:	d0dc      	beq.n	341864ca <RCCEx_GetSPICLKFreq+0xa6>
34186510:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34186514:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34186518:	e065      	b.n	341865e6 <RCCEx_GetSPICLKFreq+0x1c2>
3418651a:	4b6f      	ldr	r3, [pc, #444]	@ (341866d8 <RCCEx_GetSPICLKFreq+0x2b4>)
3418651c:	4298      	cmp	r0, r3
3418651e:	d0f1      	beq.n	34186504 <RCCEx_GetSPICLKFreq+0xe0>
34186520:	f200 808b 	bhi.w	3418663a <RCCEx_GetSPICLKFreq+0x216>
34186524:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186528:	4298      	cmp	r0, r3
3418652a:	d051      	beq.n	341865d0 <RCCEx_GetSPICLKFreq+0x1ac>
3418652c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186530:	4298      	cmp	r0, r3
34186532:	d0e7      	beq.n	34186504 <RCCEx_GetSPICLKFreq+0xe0>
34186534:	e7da      	b.n	341864ec <RCCEx_GetSPICLKFreq+0xc8>
34186536:	4b69      	ldr	r3, [pc, #420]	@ (341866dc <RCCEx_GetSPICLKFreq+0x2b8>)
34186538:	4298      	cmp	r0, r3
3418653a:	d177      	bne.n	3418662c <RCCEx_GetSPICLKFreq+0x208>
3418653c:	4b5c      	ldr	r3, [pc, #368]	@ (341866b0 <RCCEx_GetSPICLKFreq+0x28c>)
3418653e:	6858      	ldr	r0, [r3, #4]
34186540:	f010 0010 	ands.w	r0, r0, #16
34186544:	d0c1      	beq.n	341864ca <RCCEx_GetSPICLKFreq+0xa6>
34186546:	4866      	ldr	r0, [pc, #408]	@ (341866e0 <RCCEx_GetSPICLKFreq+0x2bc>)
34186548:	bd38      	pop	{r3, r4, r5, pc}
3418654a:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
3418654e:	4298      	cmp	r0, r3
34186550:	d008      	beq.n	34186564 <RCCEx_GetSPICLKFreq+0x140>
34186552:	d859      	bhi.n	34186608 <RCCEx_GetSPICLKFreq+0x1e4>
34186554:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186558:	4298      	cmp	r0, r3
3418655a:	d05b      	beq.n	34186614 <RCCEx_GetSPICLKFreq+0x1f0>
3418655c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186560:	4298      	cmp	r0, r3
34186562:	d1c3      	bne.n	341864ec <RCCEx_GetSPICLKFreq+0xc8>
34186564:	f7fc ff7c 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34186568:	4b51      	ldr	r3, [pc, #324]	@ (341866b0 <RCCEx_GetSPICLKFreq+0x28c>)
3418656a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418656c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418656e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186572:	f003 0307 	and.w	r3, r3, #7
34186576:	40d0      	lsrs	r0, r2
34186578:	40d8      	lsrs	r0, r3
3418657a:	bd38      	pop	{r3, r4, r5, pc}
3418657c:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186580:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
34186584:	d0a1      	beq.n	341864ca <RCCEx_GetSPICLKFreq+0xa6>
34186586:	f8d4 00f8 	ldr.w	r0, [r4, #248]	@ 0xf8
3418658a:	f8d4 30f8 	ldr.w	r3, [r4, #248]	@ 0xf8
3418658e:	e02a      	b.n	341865e6 <RCCEx_GetSPICLKFreq+0x1c2>
34186590:	f7fc ff66 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34186594:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186596:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186598:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418659c:	40d0      	lsrs	r0, r2
3418659e:	f3c3 3302 	ubfx	r3, r3, #12, #3
341865a2:	40d8      	lsrs	r0, r3
341865a4:	bd38      	pop	{r3, r4, r5, pc}
341865a6:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
341865aa:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341865ae:	429a      	cmp	r2, r3
341865b0:	d003      	beq.n	341865ba <RCCEx_GetSPICLKFreq+0x196>
341865b2:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
341865b6:	4298      	cmp	r0, r3
341865b8:	d198      	bne.n	341864ec <RCCEx_GetSPICLKFreq+0xc8>
341865ba:	4b3d      	ldr	r3, [pc, #244]	@ (341866b0 <RCCEx_GetSPICLKFreq+0x28c>)
341865bc:	6858      	ldr	r0, [r3, #4]
341865be:	f010 0008 	ands.w	r0, r0, #8
341865c2:	d082      	beq.n	341864ca <RCCEx_GetSPICLKFreq+0xa6>
341865c4:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341865c6:	4847      	ldr	r0, [pc, #284]	@ (341866e4 <RCCEx_GetSPICLKFreq+0x2c0>)
341865c8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341865cc:	40d8      	lsrs	r0, r3
341865ce:	bd38      	pop	{r3, r4, r5, pc}
341865d0:	4b37      	ldr	r3, [pc, #220]	@ (341866b0 <RCCEx_GetSPICLKFreq+0x28c>)
341865d2:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341865d6:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
341865da:	f43f af76 	beq.w	341864ca <RCCEx_GetSPICLKFreq+0xa6>
341865de:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
341865e2:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
341865e6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341865ea:	f3c0 4007 	ubfx	r0, r0, #16, #8
341865ee:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341865f2:	f100 0401 	add.w	r4, r0, #1
341865f6:	d04c      	beq.n	34186692 <RCCEx_GetSPICLKFreq+0x26e>
341865f8:	d842      	bhi.n	34186680 <RCCEx_GetSPICLKFreq+0x25c>
341865fa:	2b00      	cmp	r3, #0
341865fc:	d04e      	beq.n	3418669c <RCCEx_GetSPICLKFreq+0x278>
341865fe:	f7ff f86d 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34186602:	fbb0 f0f4 	udiv	r0, r0, r4
34186606:	bd38      	pop	{r3, r4, r5, pc}
34186608:	4b37      	ldr	r3, [pc, #220]	@ (341866e8 <RCCEx_GetSPICLKFreq+0x2c4>)
3418660a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418660e:	4298      	cmp	r0, r3
34186610:	f47f af6c 	bne.w	341864ec <RCCEx_GetSPICLKFreq+0xc8>
34186614:	f7fc ff24 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34186618:	4b25      	ldr	r3, [pc, #148]	@ (341866b0 <RCCEx_GetSPICLKFreq+0x28c>)
3418661a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418661c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418661e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186622:	f3c3 1302 	ubfx	r3, r3, #4, #3
34186626:	40d0      	lsrs	r0, r2
34186628:	40d8      	lsrs	r0, r3
3418662a:	bd38      	pop	{r3, r4, r5, pc}
3418662c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186630:	4298      	cmp	r0, r3
34186632:	f47f af5b 	bne.w	341864ec <RCCEx_GetSPICLKFreq+0xc8>
34186636:	482d      	ldr	r0, [pc, #180]	@ (341866ec <RCCEx_GetSPICLKFreq+0x2c8>)
34186638:	bd38      	pop	{r3, r4, r5, pc}
3418663a:	4b2d      	ldr	r3, [pc, #180]	@ (341866f0 <RCCEx_GetSPICLKFreq+0x2cc>)
3418663c:	4298      	cmp	r0, r3
3418663e:	d0c7      	beq.n	341865d0 <RCCEx_GetSPICLKFreq+0x1ac>
34186640:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
34186644:	4298      	cmp	r0, r3
34186646:	f43f af5d 	beq.w	34186504 <RCCEx_GetSPICLKFreq+0xe0>
3418664a:	e74f      	b.n	341864ec <RCCEx_GetSPICLKFreq+0xc8>
3418664c:	4b29      	ldr	r3, [pc, #164]	@ (341866f4 <RCCEx_GetSPICLKFreq+0x2d0>)
3418664e:	4298      	cmp	r0, r3
34186650:	d0b3      	beq.n	341865ba <RCCEx_GetSPICLKFreq+0x196>
34186652:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186656:	4298      	cmp	r0, r3
34186658:	d0af      	beq.n	341865ba <RCCEx_GetSPICLKFreq+0x196>
3418665a:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
3418665e:	4298      	cmp	r0, r3
34186660:	f43f af2d 	beq.w	341864be <RCCEx_GetSPICLKFreq+0x9a>
34186664:	e742      	b.n	341864ec <RCCEx_GetSPICLKFreq+0xc8>
34186666:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
3418666a:	4298      	cmp	r0, r3
3418666c:	f43f af06 	beq.w	3418647c <RCCEx_GetSPICLKFreq+0x58>
34186670:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34186674:	f420 6000 	bic.w	r0, r0, #2048	@ 0x800
34186678:	4298      	cmp	r0, r3
3418667a:	f47f af37 	bne.w	341864ec <RCCEx_GetSPICLKFreq+0xc8>
3418667e:	e6fd      	b.n	3418647c <RCCEx_GetSPICLKFreq+0x58>
34186680:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186684:	f47f af32 	bne.w	341864ec <RCCEx_GetSPICLKFreq+0xc8>
34186688:	f7ff f99c 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
3418668c:	fbb0 f0f4 	udiv	r0, r0, r4
34186690:	bd38      	pop	{r3, r4, r5, pc}
34186692:	f7ff f8dd 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34186696:	fbb0 f0f4 	udiv	r0, r0, r4
3418669a:	bd38      	pop	{r3, r4, r5, pc}
3418669c:	f7fe ff64 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
341866a0:	fbb0 f0f4 	udiv	r0, r0, r4
341866a4:	bd38      	pop	{r3, r4, r5, pc}
341866a6:	4b14      	ldr	r3, [pc, #80]	@ (341866f8 <RCCEx_GetSPICLKFreq+0x2d4>)
341866a8:	4298      	cmp	r0, r3
341866aa:	f43f af08 	beq.w	341864be <RCCEx_GetSPICLKFreq+0x9a>
341866ae:	e71d      	b.n	341864ec <RCCEx_GetSPICLKFreq+0xc8>
341866b0:	56028000 	.word	0x56028000
341866b4:	07030820 	.word	0x07030820
341866b8:	07001820 	.word	0x07001820
341866bc:	07020820 	.word	0x07020820
341866c0:	07011820 	.word	0x07011820
341866c4:	07050c20 	.word	0x07050c20
341866c8:	07041420 	.word	0x07041420
341866cc:	003d0900 	.word	0x003d0900
341866d0:	07061020 	.word	0x07061020
341866d4:	07060820 	.word	0x07060820
341866d8:	07021420 	.word	0x07021420
341866dc:	07061420 	.word	0x07061420
341866e0:	02dc6c00 	.word	0x02dc6c00
341866e4:	03d09000 	.word	0x03d09000
341866e8:	07001020 	.word	0x07001020
341866ec:	00bb8000 	.word	0x00bb8000
341866f0:	07021820 	.word	0x07021820
341866f4:	07050420 	.word	0x07050420
341866f8:	07041020 	.word	0x07041020

341866fc <RCCEx_GetSAICLKFreq>:
341866fc:	2307      	movs	r3, #7
341866fe:	4a55      	ldr	r2, [pc, #340]	@ (34186854 <RCCEx_GetSAICLKFreq+0x158>)
34186700:	b510      	push	{r4, lr}
34186702:	f8d2 415c 	ldr.w	r4, [r2, #348]	@ 0x15c
34186706:	f3c0 2204 	ubfx	r2, r0, #8, #5
3418670a:	4093      	lsls	r3, r2
3418670c:	4023      	ands	r3, r4
3418670e:	4952      	ldr	r1, [pc, #328]	@ (34186858 <RCCEx_GetSAICLKFreq+0x15c>)
34186710:	40d3      	lsrs	r3, r2
34186712:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186716:	4288      	cmp	r0, r1
34186718:	d03a      	beq.n	34186790 <RCCEx_GetSAICLKFreq+0x94>
3418671a:	d81c      	bhi.n	34186756 <RCCEx_GetSAICLKFreq+0x5a>
3418671c:	4b4f      	ldr	r3, [pc, #316]	@ (3418685c <RCCEx_GetSAICLKFreq+0x160>)
3418671e:	4298      	cmp	r0, r3
34186720:	d04f      	beq.n	341867c2 <RCCEx_GetSAICLKFreq+0xc6>
34186722:	d843      	bhi.n	341867ac <RCCEx_GetSAICLKFreq+0xb0>
34186724:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186728:	4298      	cmp	r0, r3
3418672a:	d03b      	beq.n	341867a4 <RCCEx_GetSAICLKFreq+0xa8>
3418672c:	d837      	bhi.n	3418679e <RCCEx_GetSAICLKFreq+0xa2>
3418672e:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186732:	4298      	cmp	r0, r3
34186734:	d003      	beq.n	3418673e <RCCEx_GetSAICLKFreq+0x42>
34186736:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418673a:	4298      	cmp	r0, r3
3418673c:	d15b      	bne.n	341867f6 <RCCEx_GetSAICLKFreq+0xfa>
3418673e:	f7fc fe8f 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34186742:	4b44      	ldr	r3, [pc, #272]	@ (34186854 <RCCEx_GetSAICLKFreq+0x158>)
34186744:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186746:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186748:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418674c:	f3c3 1302 	ubfx	r3, r3, #4, #3
34186750:	40d0      	lsrs	r0, r2
34186752:	40d8      	lsrs	r0, r3
34186754:	bd10      	pop	{r4, pc}
34186756:	4b42      	ldr	r3, [pc, #264]	@ (34186860 <RCCEx_GetSAICLKFreq+0x164>)
34186758:	4298      	cmp	r0, r3
3418675a:	d00b      	beq.n	34186774 <RCCEx_GetSAICLKFreq+0x78>
3418675c:	d90c      	bls.n	34186778 <RCCEx_GetSAICLKFreq+0x7c>
3418675e:	4b41      	ldr	r3, [pc, #260]	@ (34186864 <RCCEx_GetSAICLKFreq+0x168>)
34186760:	4298      	cmp	r0, r3
34186762:	d055      	beq.n	34186810 <RCCEx_GetSAICLKFreq+0x114>
34186764:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186768:	4298      	cmp	r0, r3
3418676a:	d051      	beq.n	34186810 <RCCEx_GetSAICLKFreq+0x114>
3418676c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186770:	4298      	cmp	r0, r3
34186772:	d140      	bne.n	341867f6 <RCCEx_GetSAICLKFreq+0xfa>
34186774:	483c      	ldr	r0, [pc, #240]	@ (34186868 <RCCEx_GetSAICLKFreq+0x16c>)
34186776:	bd10      	pop	{r4, pc}
34186778:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418677c:	4298      	cmp	r0, r3
3418677e:	d04b      	beq.n	34186818 <RCCEx_GetSAICLKFreq+0x11c>
34186780:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186784:	4298      	cmp	r0, r3
34186786:	d047      	beq.n	34186818 <RCCEx_GetSAICLKFreq+0x11c>
34186788:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418678c:	4298      	cmp	r0, r3
3418678e:	d132      	bne.n	341867f6 <RCCEx_GetSAICLKFreq+0xfa>
34186790:	4b30      	ldr	r3, [pc, #192]	@ (34186854 <RCCEx_GetSAICLKFreq+0x158>)
34186792:	6858      	ldr	r0, [r3, #4]
34186794:	f010 0004 	ands.w	r0, r0, #4
34186798:	d0dc      	beq.n	34186754 <RCCEx_GetSAICLKFreq+0x58>
3418679a:	4834      	ldr	r0, [pc, #208]	@ (3418686c <RCCEx_GetSAICLKFreq+0x170>)
3418679c:	bd10      	pop	{r4, pc}
3418679e:	4b34      	ldr	r3, [pc, #208]	@ (34186870 <RCCEx_GetSAICLKFreq+0x174>)
341867a0:	4298      	cmp	r0, r3
341867a2:	d128      	bne.n	341867f6 <RCCEx_GetSAICLKFreq+0xfa>
341867a4:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341867a8:	f7ff b9c6 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
341867ac:	4b31      	ldr	r3, [pc, #196]	@ (34186874 <RCCEx_GetSAICLKFreq+0x178>)
341867ae:	4298      	cmp	r0, r3
341867b0:	d023      	beq.n	341867fa <RCCEx_GetSAICLKFreq+0xfe>
341867b2:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341867b6:	4298      	cmp	r0, r3
341867b8:	d01f      	beq.n	341867fa <RCCEx_GetSAICLKFreq+0xfe>
341867ba:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341867be:	4298      	cmp	r0, r3
341867c0:	d119      	bne.n	341867f6 <RCCEx_GetSAICLKFreq+0xfa>
341867c2:	4b24      	ldr	r3, [pc, #144]	@ (34186854 <RCCEx_GetSAICLKFreq+0x158>)
341867c4:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341867c8:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
341867cc:	d0c2      	beq.n	34186754 <RCCEx_GetSAICLKFreq+0x58>
341867ce:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
341867d2:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
341867d6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341867da:	f3c0 4007 	ubfx	r0, r0, #16, #8
341867de:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341867e2:	f100 0401 	add.w	r4, r0, #1
341867e6:	d02f      	beq.n	34186848 <RCCEx_GetSAICLKFreq+0x14c>
341867e8:	d826      	bhi.n	34186838 <RCCEx_GetSAICLKFreq+0x13c>
341867ea:	b303      	cbz	r3, 3418682e <RCCEx_GetSAICLKFreq+0x132>
341867ec:	f7fe ff76 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
341867f0:	fbb0 f0f4 	udiv	r0, r0, r4
341867f4:	bd10      	pop	{r4, pc}
341867f6:	2000      	movs	r0, #0
341867f8:	bd10      	pop	{r4, pc}
341867fa:	4b16      	ldr	r3, [pc, #88]	@ (34186854 <RCCEx_GetSAICLKFreq+0x158>)
341867fc:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186800:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34186804:	d0a6      	beq.n	34186754 <RCCEx_GetSAICLKFreq+0x58>
34186806:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
3418680a:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
3418680e:	e7e2      	b.n	341867d6 <RCCEx_GetSAICLKFreq+0xda>
34186810:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186814:	f7ff ba20 	b.w	34185c58 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34186818:	4b0e      	ldr	r3, [pc, #56]	@ (34186854 <RCCEx_GetSAICLKFreq+0x158>)
3418681a:	6858      	ldr	r0, [r3, #4]
3418681c:	f010 0008 	ands.w	r0, r0, #8
34186820:	d098      	beq.n	34186754 <RCCEx_GetSAICLKFreq+0x58>
34186822:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34186824:	4814      	ldr	r0, [pc, #80]	@ (34186878 <RCCEx_GetSAICLKFreq+0x17c>)
34186826:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418682a:	40d8      	lsrs	r0, r3
3418682c:	bd10      	pop	{r4, pc}
3418682e:	f7fe fe9b 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34186832:	fbb0 f0f4 	udiv	r0, r0, r4
34186836:	bd10      	pop	{r4, pc}
34186838:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418683c:	d1db      	bne.n	341867f6 <RCCEx_GetSAICLKFreq+0xfa>
3418683e:	f7ff f8c1 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34186842:	fbb0 f0f4 	udiv	r0, r0, r4
34186846:	bd10      	pop	{r4, pc}
34186848:	f7ff f802 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
3418684c:	fbb0 f0f4 	udiv	r0, r0, r4
34186850:	bd10      	pop	{r4, pc}
34186852:	bf00      	nop
34186854:	56028000 	.word	0x56028000
34186858:	07041418 	.word	0x07041418
3418685c:	07021418 	.word	0x07021418
34186860:	07061418 	.word	0x07061418
34186864:	07071418 	.word	0x07071418
34186868:	00bb8000 	.word	0x00bb8000
3418686c:	003d0900 	.word	0x003d0900
34186870:	07011818 	.word	0x07011818
34186874:	07031418 	.word	0x07031418
34186878:	03d09000 	.word	0x03d09000

3418687c <RCCEx_GetI3CCLKFreq>:
3418687c:	b538      	push	{r3, r4, r5, lr}
3418687e:	2307      	movs	r3, #7
34186880:	4a46      	ldr	r2, [pc, #280]	@ (3418699c <RCCEx_GetI3CCLKFreq+0x120>)
34186882:	f3c0 2104 	ubfx	r1, r0, #8, #5
34186886:	f8d2 5150 	ldr.w	r5, [r2, #336]	@ 0x150
3418688a:	408b      	lsls	r3, r1
3418688c:	402b      	ands	r3, r5
3418688e:	4c44      	ldr	r4, [pc, #272]	@ (341869a0 <RCCEx_GetI3CCLKFreq+0x124>)
34186890:	40cb      	lsrs	r3, r1
34186892:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186896:	42a0      	cmp	r0, r4
34186898:	d062      	beq.n	34186960 <RCCEx_GetI3CCLKFreq+0xe4>
3418689a:	d81b      	bhi.n	341868d4 <RCCEx_GetI3CCLKFreq+0x58>
3418689c:	4b41      	ldr	r3, [pc, #260]	@ (341869a4 <RCCEx_GetI3CCLKFreq+0x128>)
3418689e:	4298      	cmp	r0, r3
341868a0:	d05a      	beq.n	34186958 <RCCEx_GetI3CCLKFreq+0xdc>
341868a2:	d831      	bhi.n	34186908 <RCCEx_GetI3CCLKFreq+0x8c>
341868a4:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341868a8:	4298      	cmp	r0, r3
341868aa:	d007      	beq.n	341868bc <RCCEx_GetI3CCLKFreq+0x40>
341868ac:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
341868b0:	4298      	cmp	r0, r3
341868b2:	d051      	beq.n	34186958 <RCCEx_GetI3CCLKFreq+0xdc>
341868b4:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341868b8:	4298      	cmp	r0, r3
341868ba:	d114      	bne.n	341868e6 <RCCEx_GetI3CCLKFreq+0x6a>
341868bc:	f7fc fdd0 	bl	34183460 <HAL_RCC_GetSysClockFreq>
341868c0:	4b36      	ldr	r3, [pc, #216]	@ (3418699c <RCCEx_GetI3CCLKFreq+0x120>)
341868c2:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341868c4:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341868c6:	f3c2 5202 	ubfx	r2, r2, #20, #3
341868ca:	f003 0307 	and.w	r3, r3, #7
341868ce:	40d0      	lsrs	r0, r2
341868d0:	40d8      	lsrs	r0, r3
341868d2:	bd38      	pop	{r3, r4, r5, pc}
341868d4:	4b34      	ldr	r3, [pc, #208]	@ (341869a8 <RCCEx_GetI3CCLKFreq+0x12c>)
341868d6:	4298      	cmp	r0, r3
341868d8:	d00f      	beq.n	341868fa <RCCEx_GetI3CCLKFreq+0x7e>
341868da:	d906      	bls.n	341868ea <RCCEx_GetI3CCLKFreq+0x6e>
341868dc:	4b33      	ldr	r3, [pc, #204]	@ (341869ac <RCCEx_GetI3CCLKFreq+0x130>)
341868de:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341868e2:	4298      	cmp	r0, r3
341868e4:	d02e      	beq.n	34186944 <RCCEx_GetI3CCLKFreq+0xc8>
341868e6:	2000      	movs	r0, #0
341868e8:	bd38      	pop	{r3, r4, r5, pc}
341868ea:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341868ee:	4298      	cmp	r0, r3
341868f0:	d036      	beq.n	34186960 <RCCEx_GetI3CCLKFreq+0xe4>
341868f2:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
341868f6:	4298      	cmp	r0, r3
341868f8:	d1f5      	bne.n	341868e6 <RCCEx_GetI3CCLKFreq+0x6a>
341868fa:	4b28      	ldr	r3, [pc, #160]	@ (3418699c <RCCEx_GetI3CCLKFreq+0x120>)
341868fc:	6858      	ldr	r0, [r3, #4]
341868fe:	f010 0004 	ands.w	r0, r0, #4
34186902:	bf18      	it	ne
34186904:	482a      	ldrne	r0, [pc, #168]	@ (341869b0 <RCCEx_GetI3CCLKFreq+0x134>)
34186906:	bd38      	pop	{r3, r4, r5, pc}
34186908:	4b2a      	ldr	r3, [pc, #168]	@ (341869b4 <RCCEx_GetI3CCLKFreq+0x138>)
3418690a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418690e:	4298      	cmp	r0, r3
34186910:	d1e9      	bne.n	341868e6 <RCCEx_GetI3CCLKFreq+0x6a>
34186912:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
34186916:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
3418691a:	d0da      	beq.n	341868d2 <RCCEx_GetI3CCLKFreq+0x56>
3418691c:	f8d2 00e8 	ldr.w	r0, [r2, #232]	@ 0xe8
34186920:	f8d2 30e8 	ldr.w	r3, [r2, #232]	@ 0xe8
34186924:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186928:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418692c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186930:	f100 0401 	add.w	r4, r0, #1
34186934:	d02c      	beq.n	34186990 <RCCEx_GetI3CCLKFreq+0x114>
34186936:	d823      	bhi.n	34186980 <RCCEx_GetI3CCLKFreq+0x104>
34186938:	b1eb      	cbz	r3, 34186976 <RCCEx_GetI3CCLKFreq+0xfa>
3418693a:	f7fe fecf 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
3418693e:	fbb0 f0f4 	udiv	r0, r0, r4
34186942:	bd38      	pop	{r3, r4, r5, pc}
34186944:	6850      	ldr	r0, [r2, #4]
34186946:	f010 0008 	ands.w	r0, r0, #8
3418694a:	d0c2      	beq.n	341868d2 <RCCEx_GetI3CCLKFreq+0x56>
3418694c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418694e:	481a      	ldr	r0, [pc, #104]	@ (341869b8 <RCCEx_GetI3CCLKFreq+0x13c>)
34186950:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186954:	40d8      	lsrs	r0, r3
34186956:	bd38      	pop	{r3, r4, r5, pc}
34186958:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418695c:	f7ff b8ec 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186960:	4b0e      	ldr	r3, [pc, #56]	@ (3418699c <RCCEx_GetI3CCLKFreq+0x120>)
34186962:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186966:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
3418696a:	d0b2      	beq.n	341868d2 <RCCEx_GetI3CCLKFreq+0x56>
3418696c:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186970:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186974:	e7d6      	b.n	34186924 <RCCEx_GetI3CCLKFreq+0xa8>
34186976:	f7fe fdf7 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
3418697a:	fbb0 f0f4 	udiv	r0, r0, r4
3418697e:	bd38      	pop	{r3, r4, r5, pc}
34186980:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186984:	d1af      	bne.n	341868e6 <RCCEx_GetI3CCLKFreq+0x6a>
34186986:	f7ff f81d 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
3418698a:	fbb0 f0f4 	udiv	r0, r0, r4
3418698e:	bd38      	pop	{r3, r4, r5, pc}
34186990:	f7fe ff5e 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34186994:	fbb0 f0f4 	udiv	r0, r0, r4
34186998:	bd38      	pop	{r3, r4, r5, pc}
3418699a:	bf00      	nop
3418699c:	56028000 	.word	0x56028000
341869a0:	0703100c 	.word	0x0703100c
341869a4:	0701140c 	.word	0x0701140c
341869a8:	0704140c 	.word	0x0704140c
341869ac:	0705100c 	.word	0x0705100c
341869b0:	003d0900 	.word	0x003d0900
341869b4:	0702100c 	.word	0x0702100c
341869b8:	03d09000 	.word	0x03d09000

341869bc <RCCEx_GetSDMMCCLKFreq>:
341869bc:	b538      	push	{r3, r4, r5, lr}
341869be:	2303      	movs	r3, #3
341869c0:	4c33      	ldr	r4, [pc, #204]	@ (34186a90 <RCCEx_GetSDMMCCLKFreq+0xd4>)
341869c2:	f3c0 2204 	ubfx	r2, r0, #8, #5
341869c6:	f8d4 5160 	ldr.w	r5, [r4, #352]	@ 0x160
341869ca:	4093      	lsls	r3, r2
341869cc:	402b      	ands	r3, r5
341869ce:	4931      	ldr	r1, [pc, #196]	@ (34186a94 <RCCEx_GetSDMMCCLKFreq+0xd8>)
341869d0:	40d3      	lsrs	r3, r2
341869d2:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341869d6:	4288      	cmp	r0, r1
341869d8:	d015      	beq.n	34186a06 <RCCEx_GetSDMMCCLKFreq+0x4a>
341869da:	d80b      	bhi.n	341869f4 <RCCEx_GetSDMMCCLKFreq+0x38>
341869dc:	4b2e      	ldr	r3, [pc, #184]	@ (34186a98 <RCCEx_GetSDMMCCLKFreq+0xdc>)
341869de:	4298      	cmp	r0, r3
341869e0:	d026      	beq.n	34186a30 <RCCEx_GetSDMMCCLKFreq+0x74>
341869e2:	d822      	bhi.n	34186a2a <RCCEx_GetSDMMCCLKFreq+0x6e>
341869e4:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341869e8:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341869ec:	4298      	cmp	r0, r3
341869ee:	d015      	beq.n	34186a1c <RCCEx_GetSDMMCCLKFreq+0x60>
341869f0:	2000      	movs	r0, #0
341869f2:	bd38      	pop	{r3, r4, r5, pc}
341869f4:	4b29      	ldr	r3, [pc, #164]	@ (34186a9c <RCCEx_GetSDMMCCLKFreq+0xe0>)
341869f6:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341869fa:	429a      	cmp	r2, r3
341869fc:	d01c      	beq.n	34186a38 <RCCEx_GetSDMMCCLKFreq+0x7c>
341869fe:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186a02:	4298      	cmp	r0, r3
34186a04:	d1f4      	bne.n	341869f0 <RCCEx_GetSDMMCCLKFreq+0x34>
34186a06:	4b22      	ldr	r3, [pc, #136]	@ (34186a90 <RCCEx_GetSDMMCCLKFreq+0xd4>)
34186a08:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186a0c:	f010 0008 	ands.w	r0, r0, #8
34186a10:	d0ef      	beq.n	341869f2 <RCCEx_GetSDMMCCLKFreq+0x36>
34186a12:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
34186a16:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
34186a1a:	e016      	b.n	34186a4a <RCCEx_GetSDMMCCLKFreq+0x8e>
34186a1c:	f7fc fd20 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34186a20:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186a22:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186a26:	40d8      	lsrs	r0, r3
34186a28:	bd38      	pop	{r3, r4, r5, pc}
34186a2a:	4b1d      	ldr	r3, [pc, #116]	@ (34186aa0 <RCCEx_GetSDMMCCLKFreq+0xe4>)
34186a2c:	4298      	cmp	r0, r3
34186a2e:	d1df      	bne.n	341869f0 <RCCEx_GetSDMMCCLKFreq+0x34>
34186a30:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186a34:	f7ff b880 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186a38:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186a3c:	f010 0010 	ands.w	r0, r0, #16
34186a40:	d0d7      	beq.n	341869f2 <RCCEx_GetSDMMCCLKFreq+0x36>
34186a42:	f8d4 00d4 	ldr.w	r0, [r4, #212]	@ 0xd4
34186a46:	f8d4 30d4 	ldr.w	r3, [r4, #212]	@ 0xd4
34186a4a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186a4e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186a52:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186a56:	f100 0401 	add.w	r4, r0, #1
34186a5a:	d013      	beq.n	34186a84 <RCCEx_GetSDMMCCLKFreq+0xc8>
34186a5c:	d805      	bhi.n	34186a6a <RCCEx_GetSDMMCCLKFreq+0xae>
34186a5e:	b163      	cbz	r3, 34186a7a <RCCEx_GetSDMMCCLKFreq+0xbe>
34186a60:	f7fe fe3c 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34186a64:	fbb0 f0f4 	udiv	r0, r0, r4
34186a68:	bd38      	pop	{r3, r4, r5, pc}
34186a6a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186a6e:	d1bf      	bne.n	341869f0 <RCCEx_GetSDMMCCLKFreq+0x34>
34186a70:	f7fe ffa8 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34186a74:	fbb0 f0f4 	udiv	r0, r0, r4
34186a78:	bd38      	pop	{r3, r4, r5, pc}
34186a7a:	f7fe fd75 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34186a7e:	fbb0 f0f4 	udiv	r0, r0, r4
34186a82:	bd38      	pop	{r3, r4, r5, pc}
34186a84:	f7fe fee4 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34186a88:	fbb0 f0f4 	udiv	r0, r0, r4
34186a8c:	bd38      	pop	{r3, r4, r5, pc}
34186a8e:	bf00      	nop
34186a90:	56028000 	.word	0x56028000
34186a94:	0302001c 	.word	0x0302001c
34186a98:	0301001c 	.word	0x0301001c
34186a9c:	0303001c 	.word	0x0303001c
34186aa0:	0301041c 	.word	0x0301041c

34186aa4 <RCCEx_GetI2CCLKFreq>:
34186aa4:	2307      	movs	r3, #7
34186aa6:	4a5f      	ldr	r2, [pc, #380]	@ (34186c24 <RCCEx_GetI2CCLKFreq+0x180>)
34186aa8:	b510      	push	{r4, lr}
34186aaa:	f8d2 4150 	ldr.w	r4, [r2, #336]	@ 0x150
34186aae:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186ab2:	4093      	lsls	r3, r2
34186ab4:	4023      	ands	r3, r4
34186ab6:	495c      	ldr	r1, [pc, #368]	@ (34186c28 <RCCEx_GetI2CCLKFreq+0x184>)
34186ab8:	40d3      	lsrs	r3, r2
34186aba:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186abe:	4288      	cmp	r0, r1
34186ac0:	d026      	beq.n	34186b10 <RCCEx_GetI2CCLKFreq+0x6c>
34186ac2:	d814      	bhi.n	34186aee <RCCEx_GetI2CCLKFreq+0x4a>
34186ac4:	4b59      	ldr	r3, [pc, #356]	@ (34186c2c <RCCEx_GetI2CCLKFreq+0x188>)
34186ac6:	4298      	cmp	r0, r3
34186ac8:	d06f      	beq.n	34186baa <RCCEx_GetI2CCLKFreq+0x106>
34186aca:	d843      	bhi.n	34186b54 <RCCEx_GetI2CCLKFreq+0xb0>
34186acc:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186ad0:	4298      	cmp	r0, r3
34186ad2:	d07a      	beq.n	34186bca <RCCEx_GetI2CCLKFreq+0x126>
34186ad4:	d864      	bhi.n	34186ba0 <RCCEx_GetI2CCLKFreq+0xfc>
34186ad6:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186ada:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186ade:	429a      	cmp	r2, r3
34186ae0:	d073      	beq.n	34186bca <RCCEx_GetI2CCLKFreq+0x126>
34186ae2:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186ae6:	4298      	cmp	r0, r3
34186ae8:	d06f      	beq.n	34186bca <RCCEx_GetI2CCLKFreq+0x126>
34186aea:	2000      	movs	r0, #0
34186aec:	bd10      	pop	{r4, pc}
34186aee:	4b50      	ldr	r3, [pc, #320]	@ (34186c30 <RCCEx_GetI2CCLKFreq+0x18c>)
34186af0:	4298      	cmp	r0, r3
34186af2:	d063      	beq.n	34186bbc <RCCEx_GetI2CCLKFreq+0x118>
34186af4:	d817      	bhi.n	34186b26 <RCCEx_GetI2CCLKFreq+0x82>
34186af6:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186afa:	4298      	cmp	r0, r3
34186afc:	d008      	beq.n	34186b10 <RCCEx_GetI2CCLKFreq+0x6c>
34186afe:	d858      	bhi.n	34186bb2 <RCCEx_GetI2CCLKFreq+0x10e>
34186b00:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186b04:	4298      	cmp	r0, r3
34186b06:	d003      	beq.n	34186b10 <RCCEx_GetI2CCLKFreq+0x6c>
34186b08:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186b0c:	4298      	cmp	r0, r3
34186b0e:	d1ec      	bne.n	34186aea <RCCEx_GetI2CCLKFreq+0x46>
34186b10:	4b44      	ldr	r3, [pc, #272]	@ (34186c24 <RCCEx_GetI2CCLKFreq+0x180>)
34186b12:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186b16:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186b1a:	d0e7      	beq.n	34186aec <RCCEx_GetI2CCLKFreq+0x48>
34186b1c:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186b20:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186b24:	e02c      	b.n	34186b80 <RCCEx_GetI2CCLKFreq+0xdc>
34186b26:	4b43      	ldr	r3, [pc, #268]	@ (34186c34 <RCCEx_GetI2CCLKFreq+0x190>)
34186b28:	4298      	cmp	r0, r3
34186b2a:	d008      	beq.n	34186b3e <RCCEx_GetI2CCLKFreq+0x9a>
34186b2c:	d859      	bhi.n	34186be2 <RCCEx_GetI2CCLKFreq+0x13e>
34186b2e:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186b32:	4298      	cmp	r0, r3
34186b34:	d042      	beq.n	34186bbc <RCCEx_GetI2CCLKFreq+0x118>
34186b36:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
34186b3a:	4298      	cmp	r0, r3
34186b3c:	d1d5      	bne.n	34186aea <RCCEx_GetI2CCLKFreq+0x46>
34186b3e:	4b39      	ldr	r3, [pc, #228]	@ (34186c24 <RCCEx_GetI2CCLKFreq+0x180>)
34186b40:	6858      	ldr	r0, [r3, #4]
34186b42:	f010 0008 	ands.w	r0, r0, #8
34186b46:	d0d1      	beq.n	34186aec <RCCEx_GetI2CCLKFreq+0x48>
34186b48:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34186b4a:	483b      	ldr	r0, [pc, #236]	@ (34186c38 <RCCEx_GetI2CCLKFreq+0x194>)
34186b4c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186b50:	40d8      	lsrs	r0, r3
34186b52:	bd10      	pop	{r4, pc}
34186b54:	4b39      	ldr	r3, [pc, #228]	@ (34186c3c <RCCEx_GetI2CCLKFreq+0x198>)
34186b56:	4298      	cmp	r0, r3
34186b58:	d008      	beq.n	34186b6c <RCCEx_GetI2CCLKFreq+0xc8>
34186b5a:	d849      	bhi.n	34186bf0 <RCCEx_GetI2CCLKFreq+0x14c>
34186b5c:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186b60:	4298      	cmp	r0, r3
34186b62:	d022      	beq.n	34186baa <RCCEx_GetI2CCLKFreq+0x106>
34186b64:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
34186b68:	4298      	cmp	r0, r3
34186b6a:	d1be      	bne.n	34186aea <RCCEx_GetI2CCLKFreq+0x46>
34186b6c:	4b2d      	ldr	r3, [pc, #180]	@ (34186c24 <RCCEx_GetI2CCLKFreq+0x180>)
34186b6e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186b72:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34186b76:	d0b9      	beq.n	34186aec <RCCEx_GetI2CCLKFreq+0x48>
34186b78:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34186b7c:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
34186b80:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186b84:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186b88:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186b8c:	f100 0401 	add.w	r4, r0, #1
34186b90:	d043      	beq.n	34186c1a <RCCEx_GetI2CCLKFreq+0x176>
34186b92:	d839      	bhi.n	34186c08 <RCCEx_GetI2CCLKFreq+0x164>
34186b94:	b39b      	cbz	r3, 34186bfe <RCCEx_GetI2CCLKFreq+0x15a>
34186b96:	f7fe fda1 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34186b9a:	fbb0 f0f4 	udiv	r0, r0, r4
34186b9e:	bd10      	pop	{r4, pc}
34186ba0:	4b27      	ldr	r3, [pc, #156]	@ (34186c40 <RCCEx_GetI2CCLKFreq+0x19c>)
34186ba2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186ba6:	4298      	cmp	r0, r3
34186ba8:	d19f      	bne.n	34186aea <RCCEx_GetI2CCLKFreq+0x46>
34186baa:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186bae:	f7fe bfc3 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186bb2:	4b24      	ldr	r3, [pc, #144]	@ (34186c44 <RCCEx_GetI2CCLKFreq+0x1a0>)
34186bb4:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186bb8:	4298      	cmp	r0, r3
34186bba:	d196      	bne.n	34186aea <RCCEx_GetI2CCLKFreq+0x46>
34186bbc:	4b19      	ldr	r3, [pc, #100]	@ (34186c24 <RCCEx_GetI2CCLKFreq+0x180>)
34186bbe:	6858      	ldr	r0, [r3, #4]
34186bc0:	f010 0004 	ands.w	r0, r0, #4
34186bc4:	bf18      	it	ne
34186bc6:	4820      	ldrne	r0, [pc, #128]	@ (34186c48 <RCCEx_GetI2CCLKFreq+0x1a4>)
34186bc8:	bd10      	pop	{r4, pc}
34186bca:	f7fc fc49 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34186bce:	4b15      	ldr	r3, [pc, #84]	@ (34186c24 <RCCEx_GetI2CCLKFreq+0x180>)
34186bd0:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186bd2:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186bd4:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186bd8:	f003 0307 	and.w	r3, r3, #7
34186bdc:	40d0      	lsrs	r0, r2
34186bde:	40d8      	lsrs	r0, r3
34186be0:	bd10      	pop	{r4, pc}
34186be2:	4b1a      	ldr	r3, [pc, #104]	@ (34186c4c <RCCEx_GetI2CCLKFreq+0x1a8>)
34186be4:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186be8:	4298      	cmp	r0, r3
34186bea:	f47f af7e 	bne.w	34186aea <RCCEx_GetI2CCLKFreq+0x46>
34186bee:	e7a6      	b.n	34186b3e <RCCEx_GetI2CCLKFreq+0x9a>
34186bf0:	4b17      	ldr	r3, [pc, #92]	@ (34186c50 <RCCEx_GetI2CCLKFreq+0x1ac>)
34186bf2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186bf6:	4298      	cmp	r0, r3
34186bf8:	f47f af77 	bne.w	34186aea <RCCEx_GetI2CCLKFreq+0x46>
34186bfc:	e7b6      	b.n	34186b6c <RCCEx_GetI2CCLKFreq+0xc8>
34186bfe:	f7fe fcb3 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34186c02:	fbb0 f0f4 	udiv	r0, r0, r4
34186c06:	bd10      	pop	{r4, pc}
34186c08:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186c0c:	f47f af6d 	bne.w	34186aea <RCCEx_GetI2CCLKFreq+0x46>
34186c10:	f7fe fed8 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34186c14:	fbb0 f0f4 	udiv	r0, r0, r4
34186c18:	bd10      	pop	{r4, pc}
34186c1a:	f7fe fe19 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34186c1e:	fbb0 f0f4 	udiv	r0, r0, r4
34186c22:	bd10      	pop	{r4, pc}
34186c24:	56028000 	.word	0x56028000
34186c28:	0703000c 	.word	0x0703000c
34186c2c:	0701080c 	.word	0x0701080c
34186c30:	0704080c 	.word	0x0704080c
34186c34:	0705040c 	.word	0x0705040c
34186c38:	03d09000 	.word	0x03d09000
34186c3c:	0702040c 	.word	0x0702040c
34186c40:	0701000c 	.word	0x0701000c
34186c44:	0704000c 	.word	0x0704000c
34186c48:	003d0900 	.word	0x003d0900
34186c4c:	0705080c 	.word	0x0705080c
34186c50:	0702080c 	.word	0x0702080c

34186c54 <RCCEx_GetLPTIMCLKFreq>:
34186c54:	b538      	push	{r3, r4, r5, lr}
34186c56:	2307      	movs	r3, #7
34186c58:	4c73      	ldr	r4, [pc, #460]	@ (34186e28 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186c5a:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186c5e:	f8d4 5170 	ldr.w	r5, [r4, #368]	@ 0x170
34186c62:	4093      	lsls	r3, r2
34186c64:	402b      	ands	r3, r5
34186c66:	4971      	ldr	r1, [pc, #452]	@ (34186e2c <RCCEx_GetLPTIMCLKFreq+0x1d8>)
34186c68:	40d3      	lsrs	r3, r2
34186c6a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186c6e:	4288      	cmp	r0, r1
34186c70:	d02e      	beq.n	34186cd0 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186c72:	d812      	bhi.n	34186c9a <RCCEx_GetLPTIMCLKFreq+0x46>
34186c74:	4b6e      	ldr	r3, [pc, #440]	@ (34186e30 <RCCEx_GetLPTIMCLKFreq+0x1dc>)
34186c76:	4298      	cmp	r0, r3
34186c78:	d076      	beq.n	34186d68 <RCCEx_GetLPTIMCLKFreq+0x114>
34186c7a:	d846      	bhi.n	34186d0a <RCCEx_GetLPTIMCLKFreq+0xb6>
34186c7c:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186c80:	4298      	cmp	r0, r3
34186c82:	d17d      	bne.n	34186d80 <RCCEx_GetLPTIMCLKFreq+0x12c>
34186c84:	f7fc fbec 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34186c88:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186c8a:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186c8c:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186c90:	40d0      	lsrs	r0, r2
34186c92:	f003 0307 	and.w	r3, r3, #7
34186c96:	40d8      	lsrs	r0, r3
34186c98:	bd38      	pop	{r3, r4, r5, pc}
34186c9a:	4b66      	ldr	r3, [pc, #408]	@ (34186e34 <RCCEx_GetLPTIMCLKFreq+0x1e0>)
34186c9c:	4298      	cmp	r0, r3
34186c9e:	f000 809a 	beq.w	34186dd6 <RCCEx_GetLPTIMCLKFreq+0x182>
34186ca2:	d846      	bhi.n	34186d32 <RCCEx_GetLPTIMCLKFreq+0xde>
34186ca4:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186ca8:	4298      	cmp	r0, r3
34186caa:	f000 808e 	beq.w	34186dca <RCCEx_GetLPTIMCLKFreq+0x176>
34186cae:	f200 8081 	bhi.w	34186db4 <RCCEx_GetLPTIMCLKFreq+0x160>
34186cb2:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186cb6:	4298      	cmp	r0, r3
34186cb8:	f000 8087 	beq.w	34186dca <RCCEx_GetLPTIMCLKFreq+0x176>
34186cbc:	f200 809c 	bhi.w	34186df8 <RCCEx_GetLPTIMCLKFreq+0x1a4>
34186cc0:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186cc4:	4298      	cmp	r0, r3
34186cc6:	d003      	beq.n	34186cd0 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186cc8:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186ccc:	4298      	cmp	r0, r3
34186cce:	d13f      	bne.n	34186d50 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186cd0:	4b55      	ldr	r3, [pc, #340]	@ (34186e28 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186cd2:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186cd6:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186cda:	d0dd      	beq.n	34186c98 <RCCEx_GetLPTIMCLKFreq+0x44>
34186cdc:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186ce0:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186ce4:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186ce8:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186cec:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186cf0:	f100 0401 	add.w	r4, r0, #1
34186cf4:	f000 8092 	beq.w	34186e1c <RCCEx_GetLPTIMCLKFreq+0x1c8>
34186cf8:	d876      	bhi.n	34186de8 <RCCEx_GetLPTIMCLKFreq+0x194>
34186cfa:	2b00      	cmp	r3, #0
34186cfc:	f000 8089 	beq.w	34186e12 <RCCEx_GetLPTIMCLKFreq+0x1be>
34186d00:	f7fe fcec 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34186d04:	fbb0 f0f4 	udiv	r0, r0, r4
34186d08:	bd38      	pop	{r3, r4, r5, pc}
34186d0a:	4b4b      	ldr	r3, [pc, #300]	@ (34186e38 <RCCEx_GetLPTIMCLKFreq+0x1e4>)
34186d0c:	4298      	cmp	r0, r3
34186d0e:	d00c      	beq.n	34186d2a <RCCEx_GetLPTIMCLKFreq+0xd6>
34186d10:	d920      	bls.n	34186d54 <RCCEx_GetLPTIMCLKFreq+0x100>
34186d12:	4b4a      	ldr	r3, [pc, #296]	@ (34186e3c <RCCEx_GetLPTIMCLKFreq+0x1e8>)
34186d14:	4298      	cmp	r0, r3
34186d16:	d0db      	beq.n	34186cd0 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186d18:	d872      	bhi.n	34186e00 <RCCEx_GetLPTIMCLKFreq+0x1ac>
34186d1a:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186d1e:	4298      	cmp	r0, r3
34186d20:	d003      	beq.n	34186d2a <RCCEx_GetLPTIMCLKFreq+0xd6>
34186d22:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186d26:	4298      	cmp	r0, r3
34186d28:	d112      	bne.n	34186d50 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186d2a:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186d2e:	f7fe bf03 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186d32:	4b43      	ldr	r3, [pc, #268]	@ (34186e40 <RCCEx_GetLPTIMCLKFreq+0x1ec>)
34186d34:	4298      	cmp	r0, r3
34186d36:	d035      	beq.n	34186da4 <RCCEx_GetLPTIMCLKFreq+0x150>
34186d38:	d82b      	bhi.n	34186d92 <RCCEx_GetLPTIMCLKFreq+0x13e>
34186d3a:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186d3e:	4298      	cmp	r0, r3
34186d40:	d049      	beq.n	34186dd6 <RCCEx_GetLPTIMCLKFreq+0x182>
34186d42:	d862      	bhi.n	34186e0a <RCCEx_GetLPTIMCLKFreq+0x1b6>
34186d44:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186d48:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186d4c:	4298      	cmp	r0, r3
34186d4e:	d042      	beq.n	34186dd6 <RCCEx_GetLPTIMCLKFreq+0x182>
34186d50:	2000      	movs	r0, #0
34186d52:	bd38      	pop	{r3, r4, r5, pc}
34186d54:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186d58:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186d5c:	429a      	cmp	r2, r3
34186d5e:	d0e4      	beq.n	34186d2a <RCCEx_GetLPTIMCLKFreq+0xd6>
34186d60:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34186d64:	4298      	cmp	r0, r3
34186d66:	d1f3      	bne.n	34186d50 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186d68:	f7fc fb7a 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34186d6c:	4b2e      	ldr	r3, [pc, #184]	@ (34186e28 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186d6e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186d70:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186d72:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186d76:	f3c3 3302 	ubfx	r3, r3, #12, #3
34186d7a:	40d0      	lsrs	r0, r2
34186d7c:	40d8      	lsrs	r0, r3
34186d7e:	bd38      	pop	{r3, r4, r5, pc}
34186d80:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186d84:	4298      	cmp	r0, r3
34186d86:	d0ef      	beq.n	34186d68 <RCCEx_GetLPTIMCLKFreq+0x114>
34186d88:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186d8c:	4298      	cmp	r0, r3
34186d8e:	d0eb      	beq.n	34186d68 <RCCEx_GetLPTIMCLKFreq+0x114>
34186d90:	e7de      	b.n	34186d50 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186d92:	4b2c      	ldr	r3, [pc, #176]	@ (34186e44 <RCCEx_GetLPTIMCLKFreq+0x1f0>)
34186d94:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186d98:	429a      	cmp	r2, r3
34186d9a:	d003      	beq.n	34186da4 <RCCEx_GetLPTIMCLKFreq+0x150>
34186d9c:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186da0:	4298      	cmp	r0, r3
34186da2:	d1d5      	bne.n	34186d50 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186da4:	f7fc fb5c 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34186da8:	4b1f      	ldr	r3, [pc, #124]	@ (34186e28 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186daa:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186dac:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186db0:	40d8      	lsrs	r0, r3
34186db2:	bd38      	pop	{r3, r4, r5, pc}
34186db4:	4b24      	ldr	r3, [pc, #144]	@ (34186e48 <RCCEx_GetLPTIMCLKFreq+0x1f4>)
34186db6:	4298      	cmp	r0, r3
34186db8:	d007      	beq.n	34186dca <RCCEx_GetLPTIMCLKFreq+0x176>
34186dba:	f503 4370 	add.w	r3, r3, #61440	@ 0xf000
34186dbe:	4298      	cmp	r0, r3
34186dc0:	d009      	beq.n	34186dd6 <RCCEx_GetLPTIMCLKFreq+0x182>
34186dc2:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186dc6:	4298      	cmp	r0, r3
34186dc8:	d1c2      	bne.n	34186d50 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186dca:	4b17      	ldr	r3, [pc, #92]	@ (34186e28 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186dcc:	6858      	ldr	r0, [r3, #4]
34186dce:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186dd2:	03c0      	lsls	r0, r0, #15
34186dd4:	bd38      	pop	{r3, r4, r5, pc}
34186dd6:	4b14      	ldr	r3, [pc, #80]	@ (34186e28 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186dd8:	685b      	ldr	r3, [r3, #4]
34186dda:	f013 0f01 	tst.w	r3, #1
34186dde:	bf14      	ite	ne
34186de0:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
34186de4:	2000      	moveq	r0, #0
34186de6:	bd38      	pop	{r3, r4, r5, pc}
34186de8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186dec:	d1b0      	bne.n	34186d50 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186dee:	f7fe fde9 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34186df2:	fbb0 f0f4 	udiv	r0, r0, r4
34186df6:	bd38      	pop	{r3, r4, r5, pc}
34186df8:	4b14      	ldr	r3, [pc, #80]	@ (34186e4c <RCCEx_GetLPTIMCLKFreq+0x1f8>)
34186dfa:	4298      	cmp	r0, r3
34186dfc:	d0e5      	beq.n	34186dca <RCCEx_GetLPTIMCLKFreq+0x176>
34186dfe:	e7a7      	b.n	34186d50 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186e00:	4b13      	ldr	r3, [pc, #76]	@ (34186e50 <RCCEx_GetLPTIMCLKFreq+0x1fc>)
34186e02:	4298      	cmp	r0, r3
34186e04:	f43f af64 	beq.w	34186cd0 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186e08:	e7a2      	b.n	34186d50 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186e0a:	4b12      	ldr	r3, [pc, #72]	@ (34186e54 <RCCEx_GetLPTIMCLKFreq+0x200>)
34186e0c:	4298      	cmp	r0, r3
34186e0e:	d0c9      	beq.n	34186da4 <RCCEx_GetLPTIMCLKFreq+0x150>
34186e10:	e79e      	b.n	34186d50 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186e12:	f7fe fba9 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34186e16:	fbb0 f0f4 	udiv	r0, r0, r4
34186e1a:	bd38      	pop	{r3, r4, r5, pc}
34186e1c:	f7fe fd18 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34186e20:	fbb0 f0f4 	udiv	r0, r0, r4
34186e24:	bd38      	pop	{r3, r4, r5, pc}
34186e26:	bf00      	nop
34186e28:	56028000 	.word	0x56028000
34186e2c:	0702102c 	.word	0x0702102c
34186e30:	0700142c 	.word	0x0700142c
34186e34:	07040c2c 	.word	0x07040c2c
34186e38:	0701102c 	.word	0x0701102c
34186e3c:	0702082c 	.word	0x0702082c
34186e40:	07050c2c 	.word	0x07050c2c
34186e44:	0705102c 	.word	0x0705102c
34186e48:	0703182c 	.word	0x0703182c
34186e4c:	07030c2c 	.word	0x07030c2c
34186e50:	07020c2c 	.word	0x07020c2c
34186e54:	0705082c 	.word	0x0705082c

34186e58 <HAL_RCCEx_GetPeriphCLKFreq>:
34186e58:	f100 4360 	add.w	r3, r0, #3758096384	@ 0xe0000000
34186e5c:	430b      	orrs	r3, r1
34186e5e:	f000 840d 	beq.w	3418767c <HAL_RCCEx_GetPeriphCLKFreq+0x824>
34186e62:	4bc2      	ldr	r3, [pc, #776]	@ (3418716c <HAL_RCCEx_GetPeriphCLKFreq+0x314>)
34186e64:	4298      	cmp	r0, r3
34186e66:	f171 0300 	sbcs.w	r3, r1, #0
34186e6a:	d333      	bcc.n	34186ed4 <HAL_RCCEx_GetPeriphCLKFreq+0x7c>
34186e6c:	2300      	movs	r3, #0
34186e6e:	f44f 5280 	mov.w	r2, #4096	@ 0x1000
34186e72:	4291      	cmp	r1, r2
34186e74:	bf08      	it	eq
34186e76:	4298      	cmpeq	r0, r3
34186e78:	f000 8357 	beq.w	3418752a <HAL_RCCEx_GetPeriphCLKFreq+0x6d2>
34186e7c:	4283      	cmp	r3, r0
34186e7e:	418a      	sbcs	r2, r1
34186e80:	d374      	bcc.n	34186f6c <HAL_RCCEx_GetPeriphCLKFreq+0x114>
34186e82:	2210      	movs	r2, #16
34186e84:	4291      	cmp	r1, r2
34186e86:	bf08      	it	eq
34186e88:	4298      	cmpeq	r0, r3
34186e8a:	f000 83f4 	beq.w	34187676 <HAL_RCCEx_GetPeriphCLKFreq+0x81e>
34186e8e:	4283      	cmp	r3, r0
34186e90:	418a      	sbcs	r2, r1
34186e92:	f080 80d2 	bcs.w	3418703a <HAL_RCCEx_GetPeriphCLKFreq+0x1e2>
34186e96:	f44f 7200 	mov.w	r2, #512	@ 0x200
34186e9a:	4291      	cmp	r1, r2
34186e9c:	bf08      	it	eq
34186e9e:	4298      	cmpeq	r0, r3
34186ea0:	f000 83f7 	beq.w	34187692 <HAL_RCCEx_GetPeriphCLKFreq+0x83a>
34186ea4:	4283      	cmp	r3, r0
34186ea6:	418a      	sbcs	r2, r1
34186ea8:	f0c0 81b6 	bcc.w	34187218 <HAL_RCCEx_GetPeriphCLKFreq+0x3c0>
34186eac:	2940      	cmp	r1, #64	@ 0x40
34186eae:	bf08      	it	eq
34186eb0:	4298      	cmpeq	r0, r3
34186eb2:	f000 814d 	beq.w	34187150 <HAL_RCCEx_GetPeriphCLKFreq+0x2f8>
34186eb6:	f5b1 7f80 	cmp.w	r1, #256	@ 0x100
34186eba:	bf08      	it	eq
34186ebc:	4298      	cmpeq	r0, r3
34186ebe:	f000 8376 	beq.w	341875ae <HAL_RCCEx_GetPeriphCLKFreq+0x756>
34186ec2:	2300      	movs	r3, #0
34186ec4:	2920      	cmp	r1, #32
34186ec6:	bf08      	it	eq
34186ec8:	4298      	cmpeq	r0, r3
34186eca:	f040 83e9 	bne.w	341876a0 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186ece:	48a8      	ldr	r0, [pc, #672]	@ (34187170 <HAL_RCCEx_GetPeriphCLKFreq+0x318>)
34186ed0:	f7ff baa8 	b.w	34186424 <RCCEx_GetSPICLKFreq>
34186ed4:	f5a0 3380 	sub.w	r3, r0, #65536	@ 0x10000
34186ed8:	430b      	orrs	r3, r1
34186eda:	f000 8399 	beq.w	34187610 <HAL_RCCEx_GetPeriphCLKFreq+0x7b8>
34186ede:	f1b0 1f01 	cmp.w	r0, #65537	@ 0x10001
34186ee2:	f171 0300 	sbcs.w	r3, r1, #0
34186ee6:	b510      	push	{r4, lr}
34186ee8:	d26b      	bcs.n	34186fc2 <HAL_RCCEx_GetPeriphCLKFreq+0x16a>
34186eea:	f5a0 7300 	sub.w	r3, r0, #512	@ 0x200
34186eee:	430b      	orrs	r3, r1
34186ef0:	f000 8391 	beq.w	34187616 <HAL_RCCEx_GetPeriphCLKFreq+0x7be>
34186ef4:	f240 2301 	movw	r3, #513	@ 0x201
34186ef8:	4298      	cmp	r0, r3
34186efa:	f171 0300 	sbcs.w	r3, r1, #0
34186efe:	f0c0 808a 	bcc.w	34187016 <HAL_RCCEx_GetPeriphCLKFreq+0x1be>
34186f02:	f5a0 5300 	sub.w	r3, r0, #8192	@ 0x2000
34186f06:	430b      	orrs	r3, r1
34186f08:	f000 8349 	beq.w	3418759e <HAL_RCCEx_GetPeriphCLKFreq+0x746>
34186f0c:	f242 0301 	movw	r3, #8193	@ 0x2001
34186f10:	4298      	cmp	r0, r3
34186f12:	f171 0300 	sbcs.w	r3, r1, #0
34186f16:	f080 815d 	bcs.w	341871d4 <HAL_RCCEx_GetPeriphCLKFreq+0x37c>
34186f1a:	f5a0 6300 	sub.w	r3, r0, #2048	@ 0x800
34186f1e:	430b      	orrs	r3, r1
34186f20:	f000 8144 	beq.w	341871ac <HAL_RCCEx_GetPeriphCLKFreq+0x354>
34186f24:	f5a0 5380 	sub.w	r3, r0, #4096	@ 0x1000
34186f28:	430b      	orrs	r3, r1
34186f2a:	f000 8333 	beq.w	34187594 <HAL_RCCEx_GetPeriphCLKFreq+0x73c>
34186f2e:	f5a0 6080 	sub.w	r0, r0, #1024	@ 0x400
34186f32:	4308      	orrs	r0, r1
34186f34:	bf18      	it	ne
34186f36:	2000      	movne	r0, #0
34186f38:	d117      	bne.n	34186f6a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186f3a:	4c8e      	ldr	r4, [pc, #568]	@ (34187174 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186f3c:	f8d4 314c 	ldr.w	r3, [r4, #332]	@ 0x14c
34186f40:	f003 0303 	and.w	r3, r3, #3
34186f44:	2b02      	cmp	r3, #2
34186f46:	f000 84ba 	beq.w	341878be <HAL_RCCEx_GetPeriphCLKFreq+0xa66>
34186f4a:	2b03      	cmp	r3, #3
34186f4c:	f000 8496 	beq.w	3418787c <HAL_RCCEx_GetPeriphCLKFreq+0xa24>
34186f50:	2b01      	cmp	r3, #1
34186f52:	f000 80d9 	beq.w	34187108 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186f56:	f7fc fa83 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34186f5a:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186f5c:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186f5e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186f62:	40d0      	lsrs	r0, r2
34186f64:	f003 0307 	and.w	r3, r3, #7
34186f68:	40d8      	lsrs	r0, r3
34186f6a:	bd10      	pop	{r4, pc}
34186f6c:	f44f 2200 	mov.w	r2, #524288	@ 0x80000
34186f70:	4291      	cmp	r1, r2
34186f72:	bf08      	it	eq
34186f74:	4298      	cmpeq	r0, r3
34186f76:	f000 836b 	beq.w	34187650 <HAL_RCCEx_GetPeriphCLKFreq+0x7f8>
34186f7a:	4283      	cmp	r3, r0
34186f7c:	418a      	sbcs	r2, r1
34186f7e:	d379      	bcc.n	34187074 <HAL_RCCEx_GetPeriphCLKFreq+0x21c>
34186f80:	f44f 3280 	mov.w	r2, #65536	@ 0x10000
34186f84:	4291      	cmp	r1, r2
34186f86:	bf08      	it	eq
34186f88:	4298      	cmpeq	r0, r3
34186f8a:	f000 830d 	beq.w	341875a8 <HAL_RCCEx_GetPeriphCLKFreq+0x750>
34186f8e:	4283      	cmp	r3, r0
34186f90:	418a      	sbcs	r2, r1
34186f92:	f0c0 815d 	bcc.w	34187250 <HAL_RCCEx_GetPeriphCLKFreq+0x3f8>
34186f96:	f5b1 4f80 	cmp.w	r1, #16384	@ 0x4000
34186f9a:	bf08      	it	eq
34186f9c:	4298      	cmpeq	r0, r3
34186f9e:	f000 80da 	beq.w	34187156 <HAL_RCCEx_GetPeriphCLKFreq+0x2fe>
34186fa2:	f5b1 4f00 	cmp.w	r1, #32768	@ 0x8000
34186fa6:	bf08      	it	eq
34186fa8:	4298      	cmpeq	r0, r3
34186faa:	f000 836a 	beq.w	34187682 <HAL_RCCEx_GetPeriphCLKFreq+0x82a>
34186fae:	2300      	movs	r3, #0
34186fb0:	f5b1 5f00 	cmp.w	r1, #8192	@ 0x2000
34186fb4:	bf08      	it	eq
34186fb6:	4298      	cmpeq	r0, r3
34186fb8:	f040 8372 	bne.w	341876a0 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186fbc:	486e      	ldr	r0, [pc, #440]	@ (34187178 <HAL_RCCEx_GetPeriphCLKFreq+0x320>)
34186fbe:	f7fe bfc5 	b.w	34185f4c <RCCEx_GetUSARTCLKFreq>
34186fc2:	f5a0 0300 	sub.w	r3, r0, #8388608	@ 0x800000
34186fc6:	430b      	orrs	r3, r1
34186fc8:	f000 8301 	beq.w	341875ce <HAL_RCCEx_GetPeriphCLKFreq+0x776>
34186fcc:	4b6b      	ldr	r3, [pc, #428]	@ (3418717c <HAL_RCCEx_GetPeriphCLKFreq+0x324>)
34186fce:	4298      	cmp	r0, r3
34186fd0:	f171 0300 	sbcs.w	r3, r1, #0
34186fd4:	d26e      	bcs.n	341870b4 <HAL_RCCEx_GetPeriphCLKFreq+0x25c>
34186fd6:	f5a0 1380 	sub.w	r3, r0, #1048576	@ 0x100000
34186fda:	430b      	orrs	r3, r1
34186fdc:	f000 82a0 	beq.w	34187520 <HAL_RCCEx_GetPeriphCLKFreq+0x6c8>
34186fe0:	4b67      	ldr	r3, [pc, #412]	@ (34187180 <HAL_RCCEx_GetPeriphCLKFreq+0x328>)
34186fe2:	4298      	cmp	r0, r3
34186fe4:	f171 0300 	sbcs.w	r3, r1, #0
34186fe8:	f080 8105 	bcs.w	341871f6 <HAL_RCCEx_GetPeriphCLKFreq+0x39e>
34186fec:	f5a0 2380 	sub.w	r3, r0, #262144	@ 0x40000
34186ff0:	430b      	orrs	r3, r1
34186ff2:	f000 80b3 	beq.w	3418715c <HAL_RCCEx_GetPeriphCLKFreq+0x304>
34186ff6:	f5a0 2300 	sub.w	r3, r0, #524288	@ 0x80000
34186ffa:	430b      	orrs	r3, r1
34186ffc:	f000 825f 	beq.w	341874be <HAL_RCCEx_GetPeriphCLKFreq+0x666>
34187000:	f5a0 3000 	sub.w	r0, r0, #131072	@ 0x20000
34187004:	4308      	orrs	r0, r1
34187006:	bf18      	it	ne
34187008:	2000      	movne	r0, #0
3418700a:	d1ae      	bne.n	34186f6a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418700c:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34187010:	485c      	ldr	r0, [pc, #368]	@ (34187184 <HAL_RCCEx_GetPeriphCLKFreq+0x32c>)
34187012:	f7ff bc33 	b.w	3418687c <RCCEx_GetI3CCLKFreq>
34187016:	1e43      	subs	r3, r0, #1
34187018:	f141 32ff 	adc.w	r2, r1, #4294967295	@ 0xffffffff
3418701c:	2b20      	cmp	r3, #32
3418701e:	f172 0200 	sbcs.w	r2, r2, #0
34187022:	f080 8630 	bcs.w	34187c86 <HAL_RCCEx_GetPeriphCLKFreq+0xe2e>
34187026:	3801      	subs	r0, #1
34187028:	f141 31ff 	adc.w	r1, r1, #4294967295	@ 0xffffffff
3418702c:	2b20      	cmp	r3, #32
3418702e:	f171 0100 	sbcs.w	r1, r1, #0
34187032:	f0c0 811c 	bcc.w	3418726e <HAL_RCCEx_GetPeriphCLKFreq+0x416>
34187036:	2000      	movs	r0, #0
34187038:	bd10      	pop	{r4, pc}
3418703a:	2202      	movs	r2, #2
3418703c:	4291      	cmp	r1, r2
3418703e:	bf08      	it	eq
34187040:	4298      	cmpeq	r0, r3
34187042:	f000 82a4 	beq.w	3418758e <HAL_RCCEx_GetPeriphCLKFreq+0x736>
34187046:	4283      	cmp	r3, r0
34187048:	418a      	sbcs	r2, r1
3418704a:	f0c0 80f4 	bcc.w	34187236 <HAL_RCCEx_GetPeriphCLKFreq+0x3de>
3418704e:	4299      	cmp	r1, r3
34187050:	bf08      	it	eq
34187052:	f1b0 4f00 	cmpeq.w	r0, #2147483648	@ 0x80000000
34187056:	f000 8086 	beq.w	34187166 <HAL_RCCEx_GetPeriphCLKFreq+0x30e>
3418705a:	2901      	cmp	r1, #1
3418705c:	bf08      	it	eq
3418705e:	4298      	cmpeq	r0, r3
34187060:	f000 82b0 	beq.w	341875c4 <HAL_RCCEx_GetPeriphCLKFreq+0x76c>
34187064:	f100 4040 	add.w	r0, r0, #3221225472	@ 0xc0000000
34187068:	4308      	orrs	r0, r1
3418706a:	f040 8319 	bne.w	341876a0 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418706e:	4846      	ldr	r0, [pc, #280]	@ (34187188 <HAL_RCCEx_GetPeriphCLKFreq+0x330>)
34187070:	f7ff bca4 	b.w	341869bc <RCCEx_GetSDMMCCLKFreq>
34187074:	f44f 0280 	mov.w	r2, #4194304	@ 0x400000
34187078:	4291      	cmp	r1, r2
3418707a:	bf08      	it	eq
3418707c:	4298      	cmpeq	r0, r3
3418707e:	f000 82f7 	beq.w	34187670 <HAL_RCCEx_GetPeriphCLKFreq+0x818>
34187082:	4283      	cmp	r3, r0
34187084:	418a      	sbcs	r2, r1
34187086:	d354      	bcc.n	34187132 <HAL_RCCEx_GetPeriphCLKFreq+0x2da>
34187088:	f5b1 1f80 	cmp.w	r1, #1048576	@ 0x100000
3418708c:	bf08      	it	eq
3418708e:	4298      	cmpeq	r0, r3
34187090:	d00d      	beq.n	341870ae <HAL_RCCEx_GetPeriphCLKFreq+0x256>
34187092:	f5b1 1f00 	cmp.w	r1, #2097152	@ 0x200000
34187096:	bf08      	it	eq
34187098:	4298      	cmpeq	r0, r3
3418709a:	f040 8301 	bne.w	341876a0 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418709e:	4a35      	ldr	r2, [pc, #212]	@ (34187174 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
341870a0:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
341870a4:	f3c3 6300 	ubfx	r3, r3, #24, #1
341870a8:	2b00      	cmp	r3, #0
341870aa:	f040 82d7 	bne.w	3418765c <HAL_RCCEx_GetPeriphCLKFreq+0x804>
341870ae:	4837      	ldr	r0, [pc, #220]	@ (3418718c <HAL_RCCEx_GetPeriphCLKFreq+0x334>)
341870b0:	f7fe bed0 	b.w	34185e54 <RCCEx_GetOTGPHYCLKFreq>
341870b4:	f100 437c 	add.w	r3, r0, #4227858432	@ 0xfc000000
341870b8:	430b      	orrs	r3, r1
341870ba:	f000 823c 	beq.w	34187536 <HAL_RCCEx_GetPeriphCLKFreq+0x6de>
341870be:	4b34      	ldr	r3, [pc, #208]	@ (34187190 <HAL_RCCEx_GetPeriphCLKFreq+0x338>)
341870c0:	4298      	cmp	r0, r3
341870c2:	f171 0300 	sbcs.w	r3, r1, #0
341870c6:	d223      	bcs.n	34187110 <HAL_RCCEx_GetPeriphCLKFreq+0x2b8>
341870c8:	f100 437f 	add.w	r3, r0, #4278190080	@ 0xff000000
341870cc:	430b      	orrs	r3, r1
341870ce:	f000 81fb 	beq.w	341874c8 <HAL_RCCEx_GetPeriphCLKFreq+0x670>
341870d2:	f100 407e 	add.w	r0, r0, #4261412864	@ 0xfe000000
341870d6:	4308      	orrs	r0, r1
341870d8:	bf18      	it	ne
341870da:	2000      	movne	r0, #0
341870dc:	f47f af45 	bne.w	34186f6a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341870e0:	4c24      	ldr	r4, [pc, #144]	@ (34187174 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
341870e2:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
341870e6:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
341870ea:	f5b3 2f80 	cmp.w	r3, #262144	@ 0x40000
341870ee:	f000 8579 	beq.w	34187be4 <HAL_RCCEx_GetPeriphCLKFreq+0xd8c>
341870f2:	f200 82fd 	bhi.w	341876f0 <HAL_RCCEx_GetPeriphCLKFreq+0x898>
341870f6:	f5b3 3f00 	cmp.w	r3, #131072	@ 0x20000
341870fa:	f000 8539 	beq.w	34187b70 <HAL_RCCEx_GetPeriphCLKFreq+0xd18>
341870fe:	f200 84be 	bhi.w	34187a7e <HAL_RCCEx_GetPeriphCLKFreq+0xc26>
34187102:	2b00      	cmp	r3, #0
34187104:	f000 857b 	beq.w	34187bfe <HAL_RCCEx_GetPeriphCLKFreq+0xda6>
34187108:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418710c:	f7fe bd14 	b.w	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
34187110:	f100 4378 	add.w	r3, r0, #4160749568	@ 0xf8000000
34187114:	430b      	orrs	r3, r1
34187116:	f000 8223 	beq.w	34187560 <HAL_RCCEx_GetPeriphCLKFreq+0x708>
3418711a:	f100 4070 	add.w	r0, r0, #4026531840	@ 0xf0000000
3418711e:	4308      	orrs	r0, r1
34187120:	bf18      	it	ne
34187122:	2000      	movne	r0, #0
34187124:	f47f af21 	bne.w	34186f6a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187128:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418712c:	4819      	ldr	r0, [pc, #100]	@ (34187194 <HAL_RCCEx_GetPeriphCLKFreq+0x33c>)
3418712e:	f7ff bae5 	b.w	341866fc <RCCEx_GetSAICLKFreq>
34187132:	f5b1 0f00 	cmp.w	r1, #8388608	@ 0x800000
34187136:	bf08      	it	eq
34187138:	4298      	cmpeq	r0, r3
3418713a:	f000 81f9 	beq.w	34187530 <HAL_RCCEx_GetPeriphCLKFreq+0x6d8>
3418713e:	f1b1 7f80 	cmp.w	r1, #16777216	@ 0x1000000
34187142:	bf08      	it	eq
34187144:	4298      	cmpeq	r0, r3
34187146:	f040 82ab 	bne.w	341876a0 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418714a:	4813      	ldr	r0, [pc, #76]	@ (34187198 <HAL_RCCEx_GetPeriphCLKFreq+0x340>)
3418714c:	f7fe bdf8 	b.w	34185d40 <RCCEx_GetXSPICLKFreq>
34187150:	4812      	ldr	r0, [pc, #72]	@ (3418719c <HAL_RCCEx_GetPeriphCLKFreq+0x344>)
34187152:	f7ff b967 	b.w	34186424 <RCCEx_GetSPICLKFreq>
34187156:	4812      	ldr	r0, [pc, #72]	@ (341871a0 <HAL_RCCEx_GetPeriphCLKFreq+0x348>)
34187158:	f7ff b82c 	b.w	341861b4 <RCCEx_GetUARTCLKFreq>
3418715c:	4811      	ldr	r0, [pc, #68]	@ (341871a4 <HAL_RCCEx_GetPeriphCLKFreq+0x34c>)
3418715e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34187162:	f7ff bd77 	b.w	34186c54 <RCCEx_GetLPTIMCLKFreq>
34187166:	4810      	ldr	r0, [pc, #64]	@ (341871a8 <HAL_RCCEx_GetPeriphCLKFreq+0x350>)
34187168:	f7ff bc28 	b.w	341869bc <RCCEx_GetSDMMCCLKFreq>
3418716c:	20000001 	.word	0x20000001
34187170:	07001420 	.word	0x07001420
34187174:	56028000 	.word	0x56028000
34187178:	07001430 	.word	0x07001430
3418717c:	00800001 	.word	0x00800001
34187180:	00100001 	.word	0x00100001
34187184:	0700140c 	.word	0x0700140c
34187188:	0300001c 	.word	0x0300001c
3418718c:	03001414 	.word	0x03001414
34187190:	04000001 	.word	0x04000001
34187194:	07001418 	.word	0x07001418
34187198:	03000814 	.word	0x03000814
3418719c:	07001820 	.word	0x07001820
341871a0:	07001830 	.word	0x07001830
341871a4:	0700082c 	.word	0x0700082c
341871a8:	0300041c 	.word	0x0300041c
341871ac:	4bd3      	ldr	r3, [pc, #844]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341871ae:	f8d3 314c 	ldr.w	r3, [r3, #332]	@ 0x14c
341871b2:	f003 0330 	and.w	r3, r3, #48	@ 0x30
341871b6:	2b20      	cmp	r3, #32
341871b8:	f000 83be 	beq.w	34187938 <HAL_RCCEx_GetPeriphCLKFreq+0xae0>
341871bc:	f200 82bf 	bhi.w	3418773e <HAL_RCCEx_GetPeriphCLKFreq+0x8e6>
341871c0:	2b00      	cmp	r3, #0
341871c2:	d1a1      	bne.n	34187108 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341871c4:	f7fc f94c 	bl	34183460 <HAL_RCC_GetSysClockFreq>
341871c8:	4bcc      	ldr	r3, [pc, #816]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341871ca:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341871cc:	f3c3 5302 	ubfx	r3, r3, #20, #3
341871d0:	40d8      	lsrs	r0, r3
341871d2:	bd10      	pop	{r4, pc}
341871d4:	f5a0 4380 	sub.w	r3, r0, #16384	@ 0x4000
341871d8:	430b      	orrs	r3, r1
341871da:	f000 81eb 	beq.w	341875b4 <HAL_RCCEx_GetPeriphCLKFreq+0x75c>
341871de:	f5a0 4000 	sub.w	r0, r0, #32768	@ 0x8000
341871e2:	4308      	orrs	r0, r1
341871e4:	bf18      	it	ne
341871e6:	2000      	movne	r0, #0
341871e8:	f47f aebf 	bne.w	34186f6a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341871ec:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341871f0:	48c3      	ldr	r0, [pc, #780]	@ (34187500 <HAL_RCCEx_GetPeriphCLKFreq+0x6a8>)
341871f2:	f7ff bc57 	b.w	34186aa4 <RCCEx_GetI2CCLKFreq>
341871f6:	f5a0 1300 	sub.w	r3, r0, #2097152	@ 0x200000
341871fa:	430b      	orrs	r3, r1
341871fc:	f000 8244 	beq.w	34187688 <HAL_RCCEx_GetPeriphCLKFreq+0x830>
34187200:	f5a0 0080 	sub.w	r0, r0, #4194304	@ 0x400000
34187204:	4308      	orrs	r0, r1
34187206:	bf18      	it	ne
34187208:	2000      	movne	r0, #0
3418720a:	f47f aeae 	bne.w	34186f6a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418720e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34187212:	48bc      	ldr	r0, [pc, #752]	@ (34187504 <HAL_RCCEx_GetPeriphCLKFreq+0x6ac>)
34187214:	f7ff bd1e 	b.w	34186c54 <RCCEx_GetLPTIMCLKFreq>
34187218:	f5b1 6f80 	cmp.w	r1, #1024	@ 0x400
3418721c:	bf08      	it	eq
3418721e:	4298      	cmpeq	r0, r3
34187220:	f000 81cd 	beq.w	341875be <HAL_RCCEx_GetPeriphCLKFreq+0x766>
34187224:	f5b1 6f00 	cmp.w	r1, #2048	@ 0x800
34187228:	bf08      	it	eq
3418722a:	4298      	cmpeq	r0, r3
3418722c:	f040 8238 	bne.w	341876a0 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34187230:	48b5      	ldr	r0, [pc, #724]	@ (34187508 <HAL_RCCEx_GetPeriphCLKFreq+0x6b0>)
34187232:	f7fe bfbf 	b.w	341861b4 <RCCEx_GetUARTCLKFreq>
34187236:	2904      	cmp	r1, #4
34187238:	bf08      	it	eq
3418723a:	4298      	cmpeq	r0, r3
3418723c:	f000 81c4 	beq.w	341875c8 <HAL_RCCEx_GetPeriphCLKFreq+0x770>
34187240:	2908      	cmp	r1, #8
34187242:	bf08      	it	eq
34187244:	4298      	cmpeq	r0, r3
34187246:	f040 822b 	bne.w	341876a0 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418724a:	48b0      	ldr	r0, [pc, #704]	@ (3418750c <HAL_RCCEx_GetPeriphCLKFreq+0x6b4>)
3418724c:	f7ff b8ea 	b.w	34186424 <RCCEx_GetSPICLKFreq>
34187250:	f5b1 3f00 	cmp.w	r1, #131072	@ 0x20000
34187254:	bf08      	it	eq
34187256:	4298      	cmpeq	r0, r3
34187258:	f000 821e 	beq.w	34187698 <HAL_RCCEx_GetPeriphCLKFreq+0x840>
3418725c:	f5b1 2f80 	cmp.w	r1, #262144	@ 0x40000
34187260:	bf08      	it	eq
34187262:	4298      	cmpeq	r0, r3
34187264:	f040 821c 	bne.w	341876a0 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34187268:	48a9      	ldr	r0, [pc, #676]	@ (34187510 <HAL_RCCEx_GetPeriphCLKFreq+0x6b8>)
3418726a:	f7fe bdf3 	b.w	34185e54 <RCCEx_GetOTGPHYCLKFreq>
3418726e:	2b1f      	cmp	r3, #31
34187270:	f63f aee1 	bhi.w	34187036 <HAL_RCCEx_GetPeriphCLKFreq+0x1de>
34187274:	a201      	add	r2, pc, #4	@ (adr r2, 3418727c <HAL_RCCEx_GetPeriphCLKFreq+0x424>)
34187276:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
3418727a:	bf00      	nop
3418727c:	34187485 	.word	0x34187485
34187280:	34187397 	.word	0x34187397
34187284:	34187037 	.word	0x34187037
34187288:	34187109 	.word	0x34187109
3418728c:	34187037 	.word	0x34187037
34187290:	34187037 	.word	0x34187037
34187294:	34187037 	.word	0x34187037
34187298:	34187359 	.word	0x34187359
3418729c:	34187037 	.word	0x34187037
341872a0:	34187037 	.word	0x34187037
341872a4:	34187037 	.word	0x34187037
341872a8:	34187037 	.word	0x34187037
341872ac:	34187037 	.word	0x34187037
341872b0:	34187037 	.word	0x34187037
341872b4:	34187037 	.word	0x34187037
341872b8:	34187327 	.word	0x34187327
341872bc:	34187037 	.word	0x34187037
341872c0:	34187037 	.word	0x34187037
341872c4:	34187037 	.word	0x34187037
341872c8:	34187037 	.word	0x34187037
341872cc:	34187037 	.word	0x34187037
341872d0:	34187037 	.word	0x34187037
341872d4:	34187037 	.word	0x34187037
341872d8:	34187037 	.word	0x34187037
341872dc:	34187037 	.word	0x34187037
341872e0:	34187037 	.word	0x34187037
341872e4:	34187037 	.word	0x34187037
341872e8:	34187037 	.word	0x34187037
341872ec:	34187037 	.word	0x34187037
341872f0:	34187037 	.word	0x34187037
341872f4:	34187037 	.word	0x34187037
341872f8:	341872fd 	.word	0x341872fd
341872fc:	4c7f      	ldr	r4, [pc, #508]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341872fe:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
34187302:	f403 5340 	and.w	r3, r3, #12288	@ 0x3000
34187306:	f5b3 5f00 	cmp.w	r3, #8192	@ 0x2000
3418730a:	f000 8334 	beq.w	34187976 <HAL_RCCEx_GetPeriphCLKFreq+0xb1e>
3418730e:	f200 8247 	bhi.w	341877a0 <HAL_RCCEx_GetPeriphCLKFreq+0x948>
34187312:	2b00      	cmp	r3, #0
34187314:	f47f aef8 	bne.w	34187108 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34187318:	f7fc f8a2 	bl	34183460 <HAL_RCC_GetSysClockFreq>
3418731c:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418731e:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187322:	40d8      	lsrs	r0, r3
34187324:	bd10      	pop	{r4, pc}
34187326:	4c75      	ldr	r4, [pc, #468]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187328:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
3418732c:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34187330:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34187334:	f000 833d 	beq.w	341879b2 <HAL_RCCEx_GetPeriphCLKFreq+0xb5a>
34187338:	f200 823d 	bhi.w	341877b6 <HAL_RCCEx_GetPeriphCLKFreq+0x95e>
3418733c:	2b00      	cmp	r3, #0
3418733e:	f47f aee3 	bne.w	34187108 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34187342:	f7fc f88d 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34187346:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34187348:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418734a:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418734e:	40d0      	lsrs	r0, r2
34187350:	f3c3 4302 	ubfx	r3, r3, #16, #3
34187354:	40d8      	lsrs	r0, r3
34187356:	bd10      	pop	{r4, pc}
34187358:	4a68      	ldr	r2, [pc, #416]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418735a:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
3418735e:	f410 3000 	ands.w	r0, r0, #131072	@ 0x20000
34187362:	f43f ae02 	beq.w	34186f6a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187366:	f8d2 3108 	ldr.w	r3, [r2, #264]	@ 0x108
3418736a:	f8d2 2108 	ldr.w	r2, [r2, #264]	@ 0x108
3418736e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34187372:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34187376:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
3418737a:	f103 0401 	add.w	r4, r3, #1
3418737e:	f000 8465 	beq.w	34187c4c <HAL_RCCEx_GetPeriphCLKFreq+0xdf4>
34187382:	f200 8352 	bhi.w	34187a2a <HAL_RCCEx_GetPeriphCLKFreq+0xbd2>
34187386:	2a00      	cmp	r2, #0
34187388:	f000 844d 	beq.w	34187c26 <HAL_RCCEx_GetPeriphCLKFreq+0xdce>
3418738c:	f7fe f9a6 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34187390:	fbb0 f0f4 	udiv	r0, r0, r4
34187394:	bd10      	pop	{r4, pc}
34187396:	4b59      	ldr	r3, [pc, #356]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187398:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
3418739c:	f003 0307 	and.w	r3, r3, #7
341873a0:	3b01      	subs	r3, #1
341873a2:	2b06      	cmp	r3, #6
341873a4:	f200 85c3 	bhi.w	34187f2e <HAL_RCCEx_GetPeriphCLKFreq+0x10d6>
341873a8:	a201      	add	r2, pc, #4	@ (adr r2, 341873b0 <HAL_RCCEx_GetPeriphCLKFreq+0x558>)
341873aa:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
341873ae:	bf00      	nop
341873b0:	34187109 	.word	0x34187109
341873b4:	341873f9 	.word	0x341873f9
341873b8:	34187437 	.word	0x34187437
341873bc:	341873e9 	.word	0x341873e9
341873c0:	341873d1 	.word	0x341873d1
341873c4:	341873cd 	.word	0x341873cd
341873c8:	34187475 	.word	0x34187475
341873cc:	4851      	ldr	r0, [pc, #324]	@ (34187514 <HAL_RCCEx_GetPeriphCLKFreq+0x6bc>)
341873ce:	bd10      	pop	{r4, pc}
341873d0:	4a4a      	ldr	r2, [pc, #296]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341873d2:	6853      	ldr	r3, [r2, #4]
341873d4:	f013 0308 	ands.w	r3, r3, #8
341873d8:	f000 845d 	beq.w	34187c96 <HAL_RCCEx_GetPeriphCLKFreq+0xe3e>
341873dc:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341873de:	484e      	ldr	r0, [pc, #312]	@ (34187518 <HAL_RCCEx_GetPeriphCLKFreq+0x6c0>)
341873e0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341873e4:	40d8      	lsrs	r0, r3
341873e6:	bd10      	pop	{r4, pc}
341873e8:	4b44      	ldr	r3, [pc, #272]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341873ea:	685b      	ldr	r3, [r3, #4]
341873ec:	f013 0304 	ands.w	r3, r3, #4
341873f0:	f040 8457 	bne.w	34187ca2 <HAL_RCCEx_GetPeriphCLKFreq+0xe4a>
341873f4:	4618      	mov	r0, r3
341873f6:	bd10      	pop	{r4, pc}
341873f8:	4a40      	ldr	r2, [pc, #256]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341873fa:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341873fe:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
34187402:	f000 843c 	beq.w	34187c7e <HAL_RCCEx_GetPeriphCLKFreq+0xe26>
34187406:	f8d2 00dc 	ldr.w	r0, [r2, #220]	@ 0xdc
3418740a:	f8d2 30dc 	ldr.w	r3, [r2, #220]	@ 0xdc
3418740e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187412:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187416:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418741a:	f100 0401 	add.w	r4, r0, #1
3418741e:	f000 855c 	beq.w	34187eda <HAL_RCCEx_GetPeriphCLKFreq+0x1082>
34187422:	f200 8513 	bhi.w	34187e4c <HAL_RCCEx_GetPeriphCLKFreq+0xff4>
34187426:	2b00      	cmp	r3, #0
34187428:	f000 855c 	beq.w	34187ee4 <HAL_RCCEx_GetPeriphCLKFreq+0x108c>
3418742c:	f7fe f956 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34187430:	fbb0 f0f4 	udiv	r0, r0, r4
34187434:	bd10      	pop	{r4, pc}
34187436:	4a31      	ldr	r2, [pc, #196]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187438:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
3418743c:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34187440:	f000 841f 	beq.w	34187c82 <HAL_RCCEx_GetPeriphCLKFreq+0xe2a>
34187444:	f8d2 00e0 	ldr.w	r0, [r2, #224]	@ 0xe0
34187448:	f8d2 30e0 	ldr.w	r3, [r2, #224]	@ 0xe0
3418744c:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187450:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187454:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187458:	f100 0401 	add.w	r4, r0, #1
3418745c:	f000 8521 	beq.w	34187ea2 <HAL_RCCEx_GetPeriphCLKFreq+0x104a>
34187460:	f200 8504 	bhi.w	34187e6c <HAL_RCCEx_GetPeriphCLKFreq+0x1014>
34187464:	2b00      	cmp	r3, #0
34187466:	f000 8551 	beq.w	34187f0c <HAL_RCCEx_GetPeriphCLKFreq+0x10b4>
3418746a:	f7fe f937 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
3418746e:	fbb0 f0f4 	udiv	r0, r0, r4
34187472:	bd10      	pop	{r4, pc}
34187474:	f7fb fff4 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34187478:	4b20      	ldr	r3, [pc, #128]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418747a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418747c:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187480:	40d8      	lsrs	r0, r3
34187482:	bd10      	pop	{r4, pc}
34187484:	4c1d      	ldr	r4, [pc, #116]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187486:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
3418748a:	f003 0370 	and.w	r3, r3, #112	@ 0x70
3418748e:	2b40      	cmp	r3, #64	@ 0x40
34187490:	f000 8367 	beq.w	34187b62 <HAL_RCCEx_GetPeriphCLKFreq+0xd0a>
34187494:	f200 8118 	bhi.w	341876c8 <HAL_RCCEx_GetPeriphCLKFreq+0x870>
34187498:	2b20      	cmp	r3, #32
3418749a:	f000 83b7 	beq.w	34187c0c <HAL_RCCEx_GetPeriphCLKFreq+0xdb4>
3418749e:	f200 82cd 	bhi.w	34187a3c <HAL_RCCEx_GetPeriphCLKFreq+0xbe4>
341874a2:	2b00      	cmp	r3, #0
341874a4:	f000 838b 	beq.w	34187bbe <HAL_RCCEx_GetPeriphCLKFreq+0xd66>
341874a8:	f7fe fb46 	bl	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
341874ac:	4b13      	ldr	r3, [pc, #76]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341874ae:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
341874b2:	f3c3 2307 	ubfx	r3, r3, #8, #8
341874b6:	3301      	adds	r3, #1
341874b8:	fbb0 f0f3 	udiv	r0, r0, r3
341874bc:	bd10      	pop	{r4, pc}
341874be:	4817      	ldr	r0, [pc, #92]	@ (3418751c <HAL_RCCEx_GetPeriphCLKFreq+0x6c4>)
341874c0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341874c4:	f7ff bbc6 	b.w	34186c54 <RCCEx_GetLPTIMCLKFreq>
341874c8:	4b0c      	ldr	r3, [pc, #48]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341874ca:	f8d3 3150 	ldr.w	r3, [r3, #336]	@ 0x150
341874ce:	f003 7340 	and.w	r3, r3, #50331648	@ 0x3000000
341874d2:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
341874d6:	f000 8210 	beq.w	341878fa <HAL_RCCEx_GetPeriphCLKFreq+0xaa2>
341874da:	f200 8120 	bhi.w	3418771e <HAL_RCCEx_GetPeriphCLKFreq+0x8c6>
341874de:	2b00      	cmp	r3, #0
341874e0:	f47f ae12 	bne.w	34187108 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341874e4:	f7fb ffbc 	bl	34183460 <HAL_RCC_GetSysClockFreq>
341874e8:	4b04      	ldr	r3, [pc, #16]	@ (341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341874ea:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341874ec:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341874ee:	f3c2 5202 	ubfx	r2, r2, #20, #3
341874f2:	f3c3 4302 	ubfx	r3, r3, #16, #3
341874f6:	40d0      	lsrs	r0, r2
341874f8:	40d8      	lsrs	r0, r3
341874fa:	bd10      	pop	{r4, pc}
341874fc:	56028000 	.word	0x56028000
34187500:	07000c0c 	.word	0x07000c0c
34187504:	0700182c 	.word	0x0700182c
34187508:	07000c30 	.word	0x07000c30
3418750c:	07000c20 	.word	0x07000c20
34187510:	03000c14 	.word	0x03000c14
34187514:	00bb8000 	.word	0x00bb8000
34187518:	03d09000 	.word	0x03d09000
3418751c:	07000c2c 	.word	0x07000c2c
34187520:	48c0      	ldr	r0, [pc, #768]	@ (34187824 <HAL_RCCEx_GetPeriphCLKFreq+0x9cc>)
34187522:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34187526:	f7ff bb95 	b.w	34186c54 <RCCEx_GetLPTIMCLKFreq>
3418752a:	48bf      	ldr	r0, [pc, #764]	@ (34187828 <HAL_RCCEx_GetPeriphCLKFreq+0x9d0>)
3418752c:	f7fe be42 	b.w	341861b4 <RCCEx_GetUARTCLKFreq>
34187530:	48be      	ldr	r0, [pc, #760]	@ (3418782c <HAL_RCCEx_GetPeriphCLKFreq+0x9d4>)
34187532:	f7fe bc05 	b.w	34185d40 <RCCEx_GetXSPICLKFreq>
34187536:	4abe      	ldr	r2, [pc, #760]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187538:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
3418753c:	f003 0330 	and.w	r3, r3, #48	@ 0x30
34187540:	2b20      	cmp	r3, #32
34187542:	f000 8254 	beq.w	341879ee <HAL_RCCEx_GetPeriphCLKFreq+0xb96>
34187546:	f200 811c 	bhi.w	34187782 <HAL_RCCEx_GetPeriphCLKFreq+0x92a>
3418754a:	2b00      	cmp	r3, #0
3418754c:	f47f addc 	bne.w	34187108 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34187550:	f7fb ff86 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34187554:	4bb6      	ldr	r3, [pc, #728]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187556:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187558:	f3c3 5302 	ubfx	r3, r3, #20, #3
3418755c:	40d8      	lsrs	r0, r3
3418755e:	bd10      	pop	{r4, pc}
34187560:	4bb3      	ldr	r3, [pc, #716]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187562:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
34187566:	f403 7340 	and.w	r3, r3, #768	@ 0x300
3418756a:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
3418756e:	f000 819d 	beq.w	341878ac <HAL_RCCEx_GetPeriphCLKFreq+0xa54>
34187572:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
34187576:	f000 818a 	beq.w	3418788e <HAL_RCCEx_GetPeriphCLKFreq+0xa36>
3418757a:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
3418757e:	f040 8184 	bne.w	3418788a <HAL_RCCEx_GetPeriphCLKFreq+0xa32>
34187582:	4bab      	ldr	r3, [pc, #684]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187584:	6858      	ldr	r0, [r3, #4]
34187586:	f3c0 0040 	ubfx	r0, r0, #1, #1
3418758a:	03c0      	lsls	r0, r0, #15
3418758c:	bd10      	pop	{r4, pc}
3418758e:	48a9      	ldr	r0, [pc, #676]	@ (34187834 <HAL_RCCEx_GetPeriphCLKFreq+0x9dc>)
34187590:	f7fe bf48 	b.w	34186424 <RCCEx_GetSPICLKFreq>
34187594:	48a8      	ldr	r0, [pc, #672]	@ (34187838 <HAL_RCCEx_GetPeriphCLKFreq+0x9e0>)
34187596:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418759a:	f7ff ba83 	b.w	34186aa4 <RCCEx_GetI2CCLKFreq>
3418759e:	48a7      	ldr	r0, [pc, #668]	@ (3418783c <HAL_RCCEx_GetPeriphCLKFreq+0x9e4>)
341875a0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341875a4:	f7ff ba7e 	b.w	34186aa4 <RCCEx_GetI2CCLKFreq>
341875a8:	48a5      	ldr	r0, [pc, #660]	@ (34187840 <HAL_RCCEx_GetPeriphCLKFreq+0x9e8>)
341875aa:	f7fe be03 	b.w	341861b4 <RCCEx_GetUARTCLKFreq>
341875ae:	48a5      	ldr	r0, [pc, #660]	@ (34187844 <HAL_RCCEx_GetPeriphCLKFreq+0x9ec>)
341875b0:	f7fe bccc 	b.w	34185f4c <RCCEx_GetUSARTCLKFreq>
341875b4:	48a4      	ldr	r0, [pc, #656]	@ (34187848 <HAL_RCCEx_GetPeriphCLKFreq+0x9f0>)
341875b6:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341875ba:	f7ff ba73 	b.w	34186aa4 <RCCEx_GetI2CCLKFreq>
341875be:	48a3      	ldr	r0, [pc, #652]	@ (3418784c <HAL_RCCEx_GetPeriphCLKFreq+0x9f4>)
341875c0:	f7fe bcc4 	b.w	34185f4c <RCCEx_GetUSARTCLKFreq>
341875c4:	f7fe bb48 	b.w	34185c58 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
341875c8:	48a1      	ldr	r0, [pc, #644]	@ (34187850 <HAL_RCCEx_GetPeriphCLKFreq+0x9f8>)
341875ca:	f7fe bf2b 	b.w	34186424 <RCCEx_GetSPICLKFreq>
341875ce:	4a98      	ldr	r2, [pc, #608]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341875d0:	f8d2 3178 	ldr.w	r3, [r2, #376]	@ 0x178
341875d4:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
341875d8:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
341875dc:	f000 8273 	beq.w	34187ac6 <HAL_RCCEx_GetPeriphCLKFreq+0xc6e>
341875e0:	d860      	bhi.n	341876a4 <HAL_RCCEx_GetPeriphCLKFreq+0x84c>
341875e2:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
341875e6:	f43f ad8f 	beq.w	34187108 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341875ea:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
341875ee:	f000 829a 	beq.w	34187b26 <HAL_RCCEx_GetPeriphCLKFreq+0xcce>
341875f2:	2b00      	cmp	r3, #0
341875f4:	f040 8351 	bne.w	34187c9a <HAL_RCCEx_GetPeriphCLKFreq+0xe42>
341875f8:	f7fb ff32 	bl	34183460 <HAL_RCC_GetSysClockFreq>
341875fc:	4b8c      	ldr	r3, [pc, #560]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341875fe:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34187600:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187602:	f3c2 5202 	ubfx	r2, r2, #20, #3
34187606:	f3c3 3302 	ubfx	r3, r3, #12, #3
3418760a:	40d0      	lsrs	r0, r2
3418760c:	40d8      	lsrs	r0, r3
3418760e:	bd10      	pop	{r4, pc}
34187610:	4890      	ldr	r0, [pc, #576]	@ (34187854 <HAL_RCCEx_GetPeriphCLKFreq+0x9fc>)
34187612:	f7ff b933 	b.w	3418687c <RCCEx_GetI3CCLKFreq>
34187616:	4c86      	ldr	r4, [pc, #536]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187618:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
3418761c:	f003 0303 	and.w	r3, r3, #3
34187620:	2b02      	cmp	r3, #2
34187622:	f000 80dd 	beq.w	341877e0 <HAL_RCCEx_GetPeriphCLKFreq+0x988>
34187626:	2b03      	cmp	r3, #3
34187628:	f000 80d4 	beq.w	341877d4 <HAL_RCCEx_GetPeriphCLKFreq+0x97c>
3418762c:	2b01      	cmp	r3, #1
3418762e:	f000 80f5 	beq.w	3418781c <HAL_RCCEx_GetPeriphCLKFreq+0x9c4>
34187632:	f7fb ff15 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34187636:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187638:	f3c3 5302 	ubfx	r3, r3, #20, #3
3418763c:	40d8      	lsrs	r0, r3
3418763e:	4b7c      	ldr	r3, [pc, #496]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187640:	f8d3 3148 	ldr.w	r3, [r3, #328]	@ 0x148
34187644:	f3c3 1303 	ubfx	r3, r3, #4, #4
34187648:	3301      	adds	r3, #1
3418764a:	fbb0 f0f3 	udiv	r0, r0, r3
3418764e:	bd10      	pop	{r4, pc}
34187650:	4a77      	ldr	r2, [pc, #476]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187652:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
34187656:	03d9      	lsls	r1, r3, #15
34187658:	f57f ae06 	bpl.w	34187268 <HAL_RCCEx_GetPeriphCLKFreq+0x410>
3418765c:	6850      	ldr	r0, [r2, #4]
3418765e:	f010 0010 	ands.w	r0, r0, #16
34187662:	d01c      	beq.n	3418769e <HAL_RCCEx_GetPeriphCLKFreq+0x846>
34187664:	6d53      	ldr	r3, [r2, #84]	@ 0x54
34187666:	065b      	lsls	r3, r3, #25
34187668:	f100 822b 	bmi.w	34187ac2 <HAL_RCCEx_GetPeriphCLKFreq+0xc6a>
3418766c:	487a      	ldr	r0, [pc, #488]	@ (34187858 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
3418766e:	4770      	bx	lr
34187670:	487a      	ldr	r0, [pc, #488]	@ (3418785c <HAL_RCCEx_GetPeriphCLKFreq+0xa04>)
34187672:	f7fe bb65 	b.w	34185d40 <RCCEx_GetXSPICLKFreq>
34187676:	487a      	ldr	r0, [pc, #488]	@ (34187860 <HAL_RCCEx_GetPeriphCLKFreq+0xa08>)
34187678:	f7fe bed4 	b.w	34186424 <RCCEx_GetSPICLKFreq>
3418767c:	4879      	ldr	r0, [pc, #484]	@ (34187864 <HAL_RCCEx_GetPeriphCLKFreq+0xa0c>)
3418767e:	f7ff b83d 	b.w	341866fc <RCCEx_GetSAICLKFreq>
34187682:	4879      	ldr	r0, [pc, #484]	@ (34187868 <HAL_RCCEx_GetPeriphCLKFreq+0xa10>)
34187684:	f7fe bd96 	b.w	341861b4 <RCCEx_GetUARTCLKFreq>
34187688:	4878      	ldr	r0, [pc, #480]	@ (3418786c <HAL_RCCEx_GetPeriphCLKFreq+0xa14>)
3418768a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418768e:	f7ff bae1 	b.w	34186c54 <RCCEx_GetLPTIMCLKFreq>
34187692:	4877      	ldr	r0, [pc, #476]	@ (34187870 <HAL_RCCEx_GetPeriphCLKFreq+0xa18>)
34187694:	f7fe bc5a 	b.w	34185f4c <RCCEx_GetUSARTCLKFreq>
34187698:	4876      	ldr	r0, [pc, #472]	@ (34187874 <HAL_RCCEx_GetPeriphCLKFreq+0xa1c>)
3418769a:	f7fe bc57 	b.w	34185f4c <RCCEx_GetUSARTCLKFreq>
3418769e:	4770      	bx	lr
341876a0:	2000      	movs	r0, #0
341876a2:	4770      	bx	lr
341876a4:	f5b3 6fa0 	cmp.w	r3, #1280	@ 0x500
341876a8:	f000 8236 	beq.w	34187b18 <HAL_RCCEx_GetPeriphCLKFreq+0xcc0>
341876ac:	f5b3 6fc0 	cmp.w	r3, #1536	@ 0x600
341876b0:	f000 8227 	beq.w	34187b02 <HAL_RCCEx_GetPeriphCLKFreq+0xcaa>
341876b4:	f5b3 6f80 	cmp.w	r3, #1024	@ 0x400
341876b8:	f040 82eb 	bne.w	34187c92 <HAL_RCCEx_GetPeriphCLKFreq+0xe3a>
341876bc:	4b5c      	ldr	r3, [pc, #368]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341876be:	6858      	ldr	r0, [r3, #4]
341876c0:	f3c0 0040 	ubfx	r0, r0, #1, #1
341876c4:	03c0      	lsls	r0, r0, #15
341876c6:	bd10      	pop	{r4, pc}
341876c8:	2b60      	cmp	r3, #96	@ 0x60
341876ca:	f000 8276 	beq.w	34187bba <HAL_RCCEx_GetPeriphCLKFreq+0xd62>
341876ce:	2b70      	cmp	r3, #112	@ 0x70
341876d0:	f000 826c 	beq.w	34187bac <HAL_RCCEx_GetPeriphCLKFreq+0xd54>
341876d4:	2b50      	cmp	r3, #80	@ 0x50
341876d6:	f040 82ce 	bne.w	34187c76 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
341876da:	6860      	ldr	r0, [r4, #4]
341876dc:	f010 0008 	ands.w	r0, r0, #8
341876e0:	f43f aee4 	beq.w	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341876e4:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
341876e6:	4864      	ldr	r0, [pc, #400]	@ (34187878 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
341876e8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341876ec:	40d8      	lsrs	r0, r3
341876ee:	e6dd      	b.n	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341876f0:	f5b3 2fc0 	cmp.w	r3, #393216	@ 0x60000
341876f4:	f000 8295 	beq.w	34187c22 <HAL_RCCEx_GetPeriphCLKFreq+0xdca>
341876f8:	f5b3 2fe0 	cmp.w	r3, #458752	@ 0x70000
341876fc:	f000 8278 	beq.w	34187bf0 <HAL_RCCEx_GetPeriphCLKFreq+0xd98>
34187700:	f5b3 2fa0 	cmp.w	r3, #327680	@ 0x50000
34187704:	f040 82d7 	bne.w	34187cb6 <HAL_RCCEx_GetPeriphCLKFreq+0xe5e>
34187708:	6863      	ldr	r3, [r4, #4]
3418770a:	f013 0308 	ands.w	r3, r3, #8
3418770e:	f000 82d0 	beq.w	34187cb2 <HAL_RCCEx_GetPeriphCLKFreq+0xe5a>
34187712:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34187714:	4858      	ldr	r0, [pc, #352]	@ (34187878 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34187716:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418771a:	40d8      	lsrs	r0, r3
3418771c:	bd10      	pop	{r4, pc}
3418771e:	f1b3 7f40 	cmp.w	r3, #50331648	@ 0x3000000
34187722:	f040 8291 	bne.w	34187c48 <HAL_RCCEx_GetPeriphCLKFreq+0xdf0>
34187726:	4a42      	ldr	r2, [pc, #264]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187728:	6853      	ldr	r3, [r2, #4]
3418772a:	f013 0308 	ands.w	r3, r3, #8
3418772e:	f000 8289 	beq.w	34187c44 <HAL_RCCEx_GetPeriphCLKFreq+0xdec>
34187732:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34187734:	4850      	ldr	r0, [pc, #320]	@ (34187878 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34187736:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418773a:	40d8      	lsrs	r0, r3
3418773c:	bd10      	pop	{r4, pc}
3418773e:	2b30      	cmp	r3, #48	@ 0x30
34187740:	f040 8293 	bne.w	34187c6a <HAL_RCCEx_GetPeriphCLKFreq+0xe12>
34187744:	4a3a      	ldr	r2, [pc, #232]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187746:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
3418774a:	f013 0308 	ands.w	r3, r3, #8
3418774e:	f000 828a 	beq.w	34187c66 <HAL_RCCEx_GetPeriphCLKFreq+0xe0e>
34187752:	f8d2 00d0 	ldr.w	r0, [r2, #208]	@ 0xd0
34187756:	f8d2 30d0 	ldr.w	r3, [r2, #208]	@ 0xd0
3418775a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418775e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187762:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187766:	f100 0401 	add.w	r4, r0, #1
3418776a:	f000 832d 	beq.w	34187dc8 <HAL_RCCEx_GetPeriphCLKFreq+0xf70>
3418776e:	f200 82d3 	bhi.w	34187d18 <HAL_RCCEx_GetPeriphCLKFreq+0xec0>
34187772:	2b00      	cmp	r3, #0
34187774:	f000 8348 	beq.w	34187e08 <HAL_RCCEx_GetPeriphCLKFreq+0xfb0>
34187778:	f7fd ffb0 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
3418777c:	fbb0 f0f4 	udiv	r0, r0, r4
34187780:	bd10      	pop	{r4, pc}
34187782:	2b30      	cmp	r3, #48	@ 0x30
34187784:	f040 8269 	bne.w	34187c5a <HAL_RCCEx_GetPeriphCLKFreq+0xe02>
34187788:	4a29      	ldr	r2, [pc, #164]	@ (34187830 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418778a:	6853      	ldr	r3, [r2, #4]
3418778c:	f013 0308 	ands.w	r3, r3, #8
34187790:	f000 8261 	beq.w	34187c56 <HAL_RCCEx_GetPeriphCLKFreq+0xdfe>
34187794:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34187796:	4838      	ldr	r0, [pc, #224]	@ (34187878 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34187798:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418779c:	40d8      	lsrs	r0, r3
3418779e:	bd10      	pop	{r4, pc}
341877a0:	f5b3 5f40 	cmp.w	r3, #12288	@ 0x3000
341877a4:	f040 825d 	bne.w	34187c62 <HAL_RCCEx_GetPeriphCLKFreq+0xe0a>
341877a8:	6863      	ldr	r3, [r4, #4]
341877aa:	f013 0310 	ands.w	r3, r3, #16
341877ae:	f040 8256 	bne.w	34187c5e <HAL_RCCEx_GetPeriphCLKFreq+0xe06>
341877b2:	4618      	mov	r0, r3
341877b4:	bd10      	pop	{r4, pc}
341877b6:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
341877ba:	f040 8241 	bne.w	34187c40 <HAL_RCCEx_GetPeriphCLKFreq+0xde8>
341877be:	6863      	ldr	r3, [r4, #4]
341877c0:	f013 0308 	ands.w	r3, r3, #8
341877c4:	f000 823a 	beq.w	34187c3c <HAL_RCCEx_GetPeriphCLKFreq+0xde4>
341877c8:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
341877ca:	482b      	ldr	r0, [pc, #172]	@ (34187878 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
341877cc:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341877d0:	40d8      	lsrs	r0, r3
341877d2:	bd10      	pop	{r4, pc}
341877d4:	6860      	ldr	r0, [r4, #4]
341877d6:	f010 0010 	ands.w	r0, r0, #16
341877da:	bf18      	it	ne
341877dc:	481e      	ldrne	r0, [pc, #120]	@ (34187858 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
341877de:	e72e      	b.n	3418763e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
341877e0:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341877e4:	f410 5080 	ands.w	r0, r0, #4096	@ 0x1000
341877e8:	f43f af29 	beq.w	3418763e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
341877ec:	f8d4 00f4 	ldr.w	r0, [r4, #244]	@ 0xf4
341877f0:	f8d4 30f4 	ldr.w	r3, [r4, #244]	@ 0xf4
341877f4:	f3c0 4007 	ubfx	r0, r0, #16, #8
341877f8:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341877fc:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187800:	f100 0401 	add.w	r4, r0, #1
34187804:	f000 82b8 	beq.w	34187d78 <HAL_RCCEx_GetPeriphCLKFreq+0xf20>
34187808:	f200 8259 	bhi.w	34187cbe <HAL_RCCEx_GetPeriphCLKFreq+0xe66>
3418780c:	2b00      	cmp	r3, #0
3418780e:	f000 82ae 	beq.w	34187d6e <HAL_RCCEx_GetPeriphCLKFreq+0xf16>
34187812:	f7fd ff63 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34187816:	fbb0 f0f4 	udiv	r0, r0, r4
3418781a:	e710      	b.n	3418763e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
3418781c:	f7fe f98c 	bl	34185b38 <RCCEx_GetCLKPCLKFreq.constprop.0>
34187820:	e70d      	b.n	3418763e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187822:	bf00      	nop
34187824:	0700102c 	.word	0x0700102c
34187828:	07001030 	.word	0x07001030
3418782c:	03000414 	.word	0x03000414
34187830:	56028000 	.word	0x56028000
34187834:	07000420 	.word	0x07000420
34187838:	0700000c 	.word	0x0700000c
3418783c:	0700040c 	.word	0x0700040c
34187840:	07000034 	.word	0x07000034
34187844:	07000030 	.word	0x07000030
34187848:	0700080c 	.word	0x0700080c
3418784c:	07000830 	.word	0x07000830
34187850:	07000820 	.word	0x07000820
34187854:	0700100c 	.word	0x0700100c
34187858:	02dc6c00 	.word	0x02dc6c00
3418785c:	03000014 	.word	0x03000014
34187860:	07001020 	.word	0x07001020
34187864:	07001818 	.word	0x07001818
34187868:	07001c30 	.word	0x07001c30
3418786c:	0700142c 	.word	0x0700142c
34187870:	07000430 	.word	0x07000430
34187874:	07000434 	.word	0x07000434
34187878:	03d09000 	.word	0x03d09000
3418787c:	6860      	ldr	r0, [r4, #4]
3418787e:	f010 0010 	ands.w	r0, r0, #16
34187882:	f43f ab72 	beq.w	34186f6a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187886:	48d1      	ldr	r0, [pc, #836]	@ (34187bcc <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34187888:	bd10      	pop	{r4, pc}
3418788a:	2000      	movs	r0, #0
3418788c:	bd10      	pop	{r4, pc}
3418788e:	4ad0      	ldr	r2, [pc, #832]	@ (34187bd0 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187890:	6850      	ldr	r0, [r2, #4]
34187892:	f010 0010 	ands.w	r0, r0, #16
34187896:	f43f ab68 	beq.w	34186f6a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418789a:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
3418789e:	48cb      	ldr	r0, [pc, #812]	@ (34187bcc <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
341878a0:	f3c3 3305 	ubfx	r3, r3, #12, #6
341878a4:	3301      	adds	r3, #1
341878a6:	fbb0 f0f3 	udiv	r0, r0, r3
341878aa:	bd10      	pop	{r4, pc}
341878ac:	4bc8      	ldr	r3, [pc, #800]	@ (34187bd0 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341878ae:	685b      	ldr	r3, [r3, #4]
341878b0:	f013 0f01 	tst.w	r3, #1
341878b4:	bf14      	ite	ne
341878b6:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
341878ba:	2000      	moveq	r0, #0
341878bc:	bd10      	pop	{r4, pc}
341878be:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341878c2:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
341878c6:	f43f ab50 	beq.w	34186f6a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341878ca:	f8d4 010c 	ldr.w	r0, [r4, #268]	@ 0x10c
341878ce:	f8d4 310c 	ldr.w	r3, [r4, #268]	@ 0x10c
341878d2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341878d6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341878da:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341878de:	f100 0401 	add.w	r4, r0, #1
341878e2:	f000 823f 	beq.w	34187d64 <HAL_RCCEx_GetPeriphCLKFreq+0xf0c>
341878e6:	f200 81f3 	bhi.w	34187cd0 <HAL_RCCEx_GetPeriphCLKFreq+0xe78>
341878ea:	2b00      	cmp	r3, #0
341878ec:	f000 8249 	beq.w	34187d82 <HAL_RCCEx_GetPeriphCLKFreq+0xf2a>
341878f0:	f7fd fef4 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
341878f4:	fbb0 f0f4 	udiv	r0, r0, r4
341878f8:	bd10      	pop	{r4, pc}
341878fa:	4ab5      	ldr	r2, [pc, #724]	@ (34187bd0 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341878fc:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187900:	f413 4300 	ands.w	r3, r3, #32768	@ 0x8000
34187904:	f000 8196 	beq.w	34187c34 <HAL_RCCEx_GetPeriphCLKFreq+0xddc>
34187908:	f8d2 0100 	ldr.w	r0, [r2, #256]	@ 0x100
3418790c:	f8d2 3100 	ldr.w	r3, [r2, #256]	@ 0x100
34187910:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187914:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187918:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418791c:	f100 0401 	add.w	r4, r0, #1
34187920:	f000 8239 	beq.w	34187d96 <HAL_RCCEx_GetPeriphCLKFreq+0xf3e>
34187924:	f200 81dd 	bhi.w	34187ce2 <HAL_RCCEx_GetPeriphCLKFreq+0xe8a>
34187928:	2b00      	cmp	r3, #0
3418792a:	f000 8243 	beq.w	34187db4 <HAL_RCCEx_GetPeriphCLKFreq+0xf5c>
3418792e:	f7fd fed5 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34187932:	fbb0 f0f4 	udiv	r0, r0, r4
34187936:	bd10      	pop	{r4, pc}
34187938:	4aa5      	ldr	r2, [pc, #660]	@ (34187bd0 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
3418793a:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
3418793e:	f013 0304 	ands.w	r3, r3, #4
34187942:	f000 8179 	beq.w	34187c38 <HAL_RCCEx_GetPeriphCLKFreq+0xde0>
34187946:	f8d2 00cc 	ldr.w	r0, [r2, #204]	@ 0xcc
3418794a:	f8d2 30cc 	ldr.w	r3, [r2, #204]	@ 0xcc
3418794e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187952:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187956:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418795a:	f100 0401 	add.w	r4, r0, #1
3418795e:	f000 821f 	beq.w	34187da0 <HAL_RCCEx_GetPeriphCLKFreq+0xf48>
34187962:	f200 81f4 	bhi.w	34187d4e <HAL_RCCEx_GetPeriphCLKFreq+0xef6>
34187966:	2b00      	cmp	r3, #0
34187968:	f000 8253 	beq.w	34187e12 <HAL_RCCEx_GetPeriphCLKFreq+0xfba>
3418796c:	f7fd feb6 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34187970:	fbb0 f0f4 	udiv	r0, r0, r4
34187974:	bd10      	pop	{r4, pc}
34187976:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
3418797a:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
3418797e:	f000 8176 	beq.w	34187c6e <HAL_RCCEx_GetPeriphCLKFreq+0xe16>
34187982:	f8d4 00f0 	ldr.w	r0, [r4, #240]	@ 0xf0
34187986:	f8d4 30f0 	ldr.w	r3, [r4, #240]	@ 0xf0
3418798a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418798e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187992:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187996:	f100 0401 	add.w	r4, r0, #1
3418799a:	f000 81f7 	beq.w	34187d8c <HAL_RCCEx_GetPeriphCLKFreq+0xf34>
3418799e:	f200 81a9 	bhi.w	34187cf4 <HAL_RCCEx_GetPeriphCLKFreq+0xe9c>
341879a2:	2b00      	cmp	r3, #0
341879a4:	f000 820b 	beq.w	34187dbe <HAL_RCCEx_GetPeriphCLKFreq+0xf66>
341879a8:	f7fd fe98 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
341879ac:	fbb0 f0f4 	udiv	r0, r0, r4
341879b0:	bd10      	pop	{r4, pc}
341879b2:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
341879b6:	f413 3380 	ands.w	r3, r3, #65536	@ 0x10000
341879ba:	f000 8139 	beq.w	34187c30 <HAL_RCCEx_GetPeriphCLKFreq+0xdd8>
341879be:	f8d4 0104 	ldr.w	r0, [r4, #260]	@ 0x104
341879c2:	f8d4 3104 	ldr.w	r3, [r4, #260]	@ 0x104
341879c6:	f3c0 4007 	ubfx	r0, r0, #16, #8
341879ca:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341879ce:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341879d2:	f100 0401 	add.w	r4, r0, #1
341879d6:	f000 820d 	beq.w	34187df4 <HAL_RCCEx_GetPeriphCLKFreq+0xf9c>
341879da:	f200 8194 	bhi.w	34187d06 <HAL_RCCEx_GetPeriphCLKFreq+0xeae>
341879de:	2b00      	cmp	r3, #0
341879e0:	f000 820d 	beq.w	34187dfe <HAL_RCCEx_GetPeriphCLKFreq+0xfa6>
341879e4:	f7fd fe7a 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
341879e8:	fbb0 f0f4 	udiv	r0, r0, r4
341879ec:	bd10      	pop	{r4, pc}
341879ee:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341879f2:	f413 2300 	ands.w	r3, r3, #524288	@ 0x80000
341879f6:	f000 813c 	beq.w	34187c72 <HAL_RCCEx_GetPeriphCLKFreq+0xe1a>
341879fa:	f8d2 0110 	ldr.w	r0, [r2, #272]	@ 0x110
341879fe:	f8d2 3110 	ldr.w	r3, [r2, #272]	@ 0x110
34187a02:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187a06:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187a0a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187a0e:	f100 0401 	add.w	r4, r0, #1
34187a12:	f000 81de 	beq.w	34187dd2 <HAL_RCCEx_GetPeriphCLKFreq+0xf7a>
34187a16:	f200 8191 	bhi.w	34187d3c <HAL_RCCEx_GetPeriphCLKFreq+0xee4>
34187a1a:	2b00      	cmp	r3, #0
34187a1c:	f000 81c5 	beq.w	34187daa <HAL_RCCEx_GetPeriphCLKFreq+0xf52>
34187a20:	f7fd fe5c 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34187a24:	fbb0 f0f4 	udiv	r0, r0, r4
34187a28:	bd10      	pop	{r4, pc}
34187a2a:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
34187a2e:	f040 8144 	bne.w	34187cba <HAL_RCCEx_GetPeriphCLKFreq+0xe62>
34187a32:	f7fd ffc7 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187a36:	fbb0 f0f4 	udiv	r0, r0, r4
34187a3a:	bd10      	pop	{r4, pc}
34187a3c:	2b30      	cmp	r3, #48	@ 0x30
34187a3e:	f040 811a 	bne.w	34187c76 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34187a42:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34187a46:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34187a4a:	f43f ad2f 	beq.w	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187a4e:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
34187a52:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
34187a56:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187a5a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187a5e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187a62:	f100 0401 	add.w	r4, r0, #1
34187a66:	f000 81bf 	beq.w	34187de8 <HAL_RCCEx_GetPeriphCLKFreq+0xf90>
34187a6a:	f200 815e 	bhi.w	34187d2a <HAL_RCCEx_GetPeriphCLKFreq+0xed2>
34187a6e:	2b00      	cmp	r3, #0
34187a70:	f000 81b4 	beq.w	34187ddc <HAL_RCCEx_GetPeriphCLKFreq+0xf84>
34187a74:	f7fd fe32 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34187a78:	fbb0 f0f4 	udiv	r0, r0, r4
34187a7c:	e516      	b.n	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187a7e:	f5b3 3f40 	cmp.w	r3, #196608	@ 0x30000
34187a82:	f040 816d 	bne.w	34187d60 <HAL_RCCEx_GetPeriphCLKFreq+0xf08>
34187a86:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187a8a:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34187a8e:	f000 810c 	beq.w	34187caa <HAL_RCCEx_GetPeriphCLKFreq+0xe52>
34187a92:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
34187a96:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
34187a9a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187a9e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187aa2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187aa6:	f100 0401 	add.w	r4, r0, #1
34187aaa:	f000 820c 	beq.w	34187ec6 <HAL_RCCEx_GetPeriphCLKFreq+0x106e>
34187aae:	f200 81bd 	bhi.w	34187e2c <HAL_RCCEx_GetPeriphCLKFreq+0xfd4>
34187ab2:	2b00      	cmp	r3, #0
34187ab4:	f000 81e4 	beq.w	34187e80 <HAL_RCCEx_GetPeriphCLKFreq+0x1028>
34187ab8:	f7fd fe10 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34187abc:	fbb0 f0f4 	udiv	r0, r0, r4
34187ac0:	bd10      	pop	{r4, pc}
34187ac2:	4844      	ldr	r0, [pc, #272]	@ (34187bd4 <HAL_RCCEx_GetPeriphCLKFreq+0xd7c>)
34187ac4:	4770      	bx	lr
34187ac6:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187aca:	f413 5300 	ands.w	r3, r3, #8192	@ 0x2000
34187ace:	f000 80dc 	beq.w	34187c8a <HAL_RCCEx_GetPeriphCLKFreq+0xe32>
34187ad2:	f8d2 00f8 	ldr.w	r0, [r2, #248]	@ 0xf8
34187ad6:	f8d2 30f8 	ldr.w	r3, [r2, #248]	@ 0xf8
34187ada:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187ade:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187ae2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187ae6:	f100 0401 	add.w	r4, r0, #1
34187aea:	f000 81e3 	beq.w	34187eb4 <HAL_RCCEx_GetPeriphCLKFreq+0x105c>
34187aee:	f200 81a5 	bhi.w	34187e3c <HAL_RCCEx_GetPeriphCLKFreq+0xfe4>
34187af2:	2b00      	cmp	r3, #0
34187af4:	f000 8200 	beq.w	34187ef8 <HAL_RCCEx_GetPeriphCLKFreq+0x10a0>
34187af8:	f7fd fdf0 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34187afc:	fbb0 f0f4 	udiv	r0, r0, r4
34187b00:	bd10      	pop	{r4, pc}
34187b02:	6853      	ldr	r3, [r2, #4]
34187b04:	0718      	lsls	r0, r3, #28
34187b06:	f140 80c2 	bpl.w	34187c8e <HAL_RCCEx_GetPeriphCLKFreq+0xe36>
34187b0a:	4b31      	ldr	r3, [pc, #196]	@ (34187bd0 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187b0c:	4832      	ldr	r0, [pc, #200]	@ (34187bd8 <HAL_RCCEx_GetPeriphCLKFreq+0xd80>)
34187b0e:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34187b10:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187b14:	40d8      	lsrs	r0, r3
34187b16:	bd10      	pop	{r4, pc}
34187b18:	6853      	ldr	r3, [r2, #4]
34187b1a:	f013 0304 	ands.w	r3, r3, #4
34187b1e:	f040 80be 	bne.w	34187c9e <HAL_RCCEx_GetPeriphCLKFreq+0xe46>
34187b22:	4618      	mov	r0, r3
34187b24:	bd10      	pop	{r4, pc}
34187b26:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187b2a:	05dc      	lsls	r4, r3, #23
34187b2c:	f140 80a5 	bpl.w	34187c7a <HAL_RCCEx_GetPeriphCLKFreq+0xe22>
34187b30:	4b27      	ldr	r3, [pc, #156]	@ (34187bd0 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187b32:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34187b36:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34187b3a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187b3e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187b42:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187b46:	f100 0401 	add.w	r4, r0, #1
34187b4a:	f000 81c1 	beq.w	34187ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x1078>
34187b4e:	f200 8185 	bhi.w	34187e5c <HAL_RCCEx_GetPeriphCLKFreq+0x1004>
34187b52:	2b00      	cmp	r3, #0
34187b54:	f000 81d5 	beq.w	34187f02 <HAL_RCCEx_GetPeriphCLKFreq+0x10aa>
34187b58:	f7fd fdc0 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34187b5c:	fbb0 f0f4 	udiv	r0, r0, r4
34187b60:	bd10      	pop	{r4, pc}
34187b62:	6860      	ldr	r0, [r4, #4]
34187b64:	f010 0004 	ands.w	r0, r0, #4
34187b68:	f43f aca0 	beq.w	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187b6c:	481b      	ldr	r0, [pc, #108]	@ (34187bdc <HAL_RCCEx_GetPeriphCLKFreq+0xd84>)
34187b6e:	e49d      	b.n	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187b70:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187b74:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
34187b78:	f000 8095 	beq.w	34187ca6 <HAL_RCCEx_GetPeriphCLKFreq+0xe4e>
34187b7c:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
34187b80:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
34187b84:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187b88:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187b8c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187b90:	f100 0401 	add.w	r4, r0, #1
34187b94:	f000 8180 	beq.w	34187e98 <HAL_RCCEx_GetPeriphCLKFreq+0x1040>
34187b98:	f200 8140 	bhi.w	34187e1c <HAL_RCCEx_GetPeriphCLKFreq+0xfc4>
34187b9c:	2b00      	cmp	r3, #0
34187b9e:	f000 8176 	beq.w	34187e8e <HAL_RCCEx_GetPeriphCLKFreq+0x1036>
34187ba2:	f7fd fd9b 	bl	341856dc <HAL_RCCEx_GetPLL2CLKFreq>
34187ba6:	fbb0 f0f4 	udiv	r0, r0, r4
34187baa:	bd10      	pop	{r4, pc}
34187bac:	f7fb fc58 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34187bb0:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187bb2:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187bb6:	40d8      	lsrs	r0, r3
34187bb8:	e478      	b.n	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187bba:	4809      	ldr	r0, [pc, #36]	@ (34187be0 <HAL_RCCEx_GetPeriphCLKFreq+0xd88>)
34187bbc:	e476      	b.n	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187bbe:	f7fb fc4f 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34187bc2:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187bc4:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187bc8:	40d8      	lsrs	r0, r3
34187bca:	e46f      	b.n	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187bcc:	02dc6c00 	.word	0x02dc6c00
34187bd0:	56028000 	.word	0x56028000
34187bd4:	016e3600 	.word	0x016e3600
34187bd8:	03d09000 	.word	0x03d09000
34187bdc:	003d0900 	.word	0x003d0900
34187be0:	00bb8000 	.word	0x00bb8000
34187be4:	6863      	ldr	r3, [r4, #4]
34187be6:	f013 0304 	ands.w	r3, r3, #4
34187bea:	d160      	bne.n	34187cae <HAL_RCCEx_GetPeriphCLKFreq+0xe56>
34187bec:	4618      	mov	r0, r3
34187bee:	bd10      	pop	{r4, pc}
34187bf0:	f7fb fc36 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34187bf4:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187bf6:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187bfa:	40d8      	lsrs	r0, r3
34187bfc:	bd10      	pop	{r4, pc}
34187bfe:	f7fb fc2f 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34187c02:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187c04:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187c08:	40d8      	lsrs	r0, r3
34187c0a:	bd10      	pop	{r4, pc}
34187c0c:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34187c10:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34187c14:	f43f ac4a 	beq.w	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187c18:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
34187c1c:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
34187c20:	e719      	b.n	34187a56 <HAL_RCCEx_GetPeriphCLKFreq+0xbfe>
34187c22:	48c7      	ldr	r0, [pc, #796]	@ (34187f40 <HAL_RCCEx_GetPeriphCLKFreq+0x10e8>)
34187c24:	bd10      	pop	{r4, pc}
34187c26:	f7fd fc9f 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187c2a:	fbb0 f0f4 	udiv	r0, r0, r4
34187c2e:	bd10      	pop	{r4, pc}
34187c30:	4618      	mov	r0, r3
34187c32:	bd10      	pop	{r4, pc}
34187c34:	4618      	mov	r0, r3
34187c36:	bd10      	pop	{r4, pc}
34187c38:	4618      	mov	r0, r3
34187c3a:	bd10      	pop	{r4, pc}
34187c3c:	4618      	mov	r0, r3
34187c3e:	bd10      	pop	{r4, pc}
34187c40:	2000      	movs	r0, #0
34187c42:	bd10      	pop	{r4, pc}
34187c44:	4618      	mov	r0, r3
34187c46:	bd10      	pop	{r4, pc}
34187c48:	2000      	movs	r0, #0
34187c4a:	bd10      	pop	{r4, pc}
34187c4c:	f7fd fe00 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187c50:	fbb0 f0f4 	udiv	r0, r0, r4
34187c54:	bd10      	pop	{r4, pc}
34187c56:	4618      	mov	r0, r3
34187c58:	bd10      	pop	{r4, pc}
34187c5a:	2000      	movs	r0, #0
34187c5c:	bd10      	pop	{r4, pc}
34187c5e:	48b9      	ldr	r0, [pc, #740]	@ (34187f44 <HAL_RCCEx_GetPeriphCLKFreq+0x10ec>)
34187c60:	bd10      	pop	{r4, pc}
34187c62:	2000      	movs	r0, #0
34187c64:	bd10      	pop	{r4, pc}
34187c66:	4618      	mov	r0, r3
34187c68:	bd10      	pop	{r4, pc}
34187c6a:	2000      	movs	r0, #0
34187c6c:	bd10      	pop	{r4, pc}
34187c6e:	4618      	mov	r0, r3
34187c70:	bd10      	pop	{r4, pc}
34187c72:	4618      	mov	r0, r3
34187c74:	bd10      	pop	{r4, pc}
34187c76:	2000      	movs	r0, #0
34187c78:	e418      	b.n	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187c7a:	2000      	movs	r0, #0
34187c7c:	bd10      	pop	{r4, pc}
34187c7e:	4618      	mov	r0, r3
34187c80:	bd10      	pop	{r4, pc}
34187c82:	4618      	mov	r0, r3
34187c84:	bd10      	pop	{r4, pc}
34187c86:	2000      	movs	r0, #0
34187c88:	bd10      	pop	{r4, pc}
34187c8a:	4618      	mov	r0, r3
34187c8c:	bd10      	pop	{r4, pc}
34187c8e:	2000      	movs	r0, #0
34187c90:	bd10      	pop	{r4, pc}
34187c92:	2000      	movs	r0, #0
34187c94:	bd10      	pop	{r4, pc}
34187c96:	4618      	mov	r0, r3
34187c98:	bd10      	pop	{r4, pc}
34187c9a:	2000      	movs	r0, #0
34187c9c:	bd10      	pop	{r4, pc}
34187c9e:	48aa      	ldr	r0, [pc, #680]	@ (34187f48 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187ca0:	bd10      	pop	{r4, pc}
34187ca2:	48a9      	ldr	r0, [pc, #676]	@ (34187f48 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187ca4:	bd10      	pop	{r4, pc}
34187ca6:	4618      	mov	r0, r3
34187ca8:	bd10      	pop	{r4, pc}
34187caa:	4618      	mov	r0, r3
34187cac:	bd10      	pop	{r4, pc}
34187cae:	48a6      	ldr	r0, [pc, #664]	@ (34187f48 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187cb0:	bd10      	pop	{r4, pc}
34187cb2:	4618      	mov	r0, r3
34187cb4:	bd10      	pop	{r4, pc}
34187cb6:	2000      	movs	r0, #0
34187cb8:	bd10      	pop	{r4, pc}
34187cba:	2000      	movs	r0, #0
34187cbc:	bd10      	pop	{r4, pc}
34187cbe:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187cc2:	f040 8114 	bne.w	34187eee <HAL_RCCEx_GetPeriphCLKFreq+0x1096>
34187cc6:	f7fd fe7d 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187cca:	fbb0 f0f4 	udiv	r0, r0, r4
34187cce:	e4b6      	b.n	3418763e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187cd0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187cd4:	f040 810e 	bne.w	34187ef4 <HAL_RCCEx_GetPeriphCLKFreq+0x109c>
34187cd8:	f7fd fe74 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187cdc:	fbb0 f0f4 	udiv	r0, r0, r4
34187ce0:	bd10      	pop	{r4, pc}
34187ce2:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187ce6:	f040 80ea 	bne.w	34187ebe <HAL_RCCEx_GetPeriphCLKFreq+0x1066>
34187cea:	f7fd fe6b 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187cee:	fbb0 f0f4 	udiv	r0, r0, r4
34187cf2:	bd10      	pop	{r4, pc}
34187cf4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187cf8:	f040 80c0 	bne.w	34187e7c <HAL_RCCEx_GetPeriphCLKFreq+0x1024>
34187cfc:	f7fd fe62 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187d00:	fbb0 f0f4 	udiv	r0, r0, r4
34187d04:	bd10      	pop	{r4, pc}
34187d06:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187d0a:	f040 80da 	bne.w	34187ec2 <HAL_RCCEx_GetPeriphCLKFreq+0x106a>
34187d0e:	f7fd fe59 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187d12:	fbb0 f0f4 	udiv	r0, r0, r4
34187d16:	bd10      	pop	{r4, pc}
34187d18:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187d1c:	f040 80c8 	bne.w	34187eb0 <HAL_RCCEx_GetPeriphCLKFreq+0x1058>
34187d20:	f7fd fe50 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187d24:	fbb0 f0f4 	udiv	r0, r0, r4
34187d28:	bd10      	pop	{r4, pc}
34187d2a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187d2e:	d1a2      	bne.n	34187c76 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34187d30:	f7fd fe48 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187d34:	fbb0 f0f4 	udiv	r0, r0, r4
34187d38:	f7ff bbb8 	b.w	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187d3c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187d40:	f040 80a3 	bne.w	34187e8a <HAL_RCCEx_GetPeriphCLKFreq+0x1032>
34187d44:	f7fd fe3e 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187d48:	fbb0 f0f4 	udiv	r0, r0, r4
34187d4c:	bd10      	pop	{r4, pc}
34187d4e:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187d52:	f040 80ab 	bne.w	34187eac <HAL_RCCEx_GetPeriphCLKFreq+0x1054>
34187d56:	f7fd fe35 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187d5a:	fbb0 f0f4 	udiv	r0, r0, r4
34187d5e:	bd10      	pop	{r4, pc}
34187d60:	2000      	movs	r0, #0
34187d62:	bd10      	pop	{r4, pc}
34187d64:	f7fd fd74 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187d68:	fbb0 f0f4 	udiv	r0, r0, r4
34187d6c:	bd10      	pop	{r4, pc}
34187d6e:	f7fd fbfb 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187d72:	fbb0 f0f4 	udiv	r0, r0, r4
34187d76:	e462      	b.n	3418763e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187d78:	f7fd fd6a 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187d7c:	fbb0 f0f4 	udiv	r0, r0, r4
34187d80:	e45d      	b.n	3418763e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187d82:	f7fd fbf1 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187d86:	fbb0 f0f4 	udiv	r0, r0, r4
34187d8a:	bd10      	pop	{r4, pc}
34187d8c:	f7fd fd60 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187d90:	fbb0 f0f4 	udiv	r0, r0, r4
34187d94:	bd10      	pop	{r4, pc}
34187d96:	f7fd fd5b 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187d9a:	fbb0 f0f4 	udiv	r0, r0, r4
34187d9e:	bd10      	pop	{r4, pc}
34187da0:	f7fd fd56 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187da4:	fbb0 f0f4 	udiv	r0, r0, r4
34187da8:	bd10      	pop	{r4, pc}
34187daa:	f7fd fbdd 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187dae:	fbb0 f0f4 	udiv	r0, r0, r4
34187db2:	bd10      	pop	{r4, pc}
34187db4:	f7fd fbd8 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187db8:	fbb0 f0f4 	udiv	r0, r0, r4
34187dbc:	bd10      	pop	{r4, pc}
34187dbe:	f7fd fbd3 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187dc2:	fbb0 f0f4 	udiv	r0, r0, r4
34187dc6:	bd10      	pop	{r4, pc}
34187dc8:	f7fd fd42 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187dcc:	fbb0 f0f4 	udiv	r0, r0, r4
34187dd0:	bd10      	pop	{r4, pc}
34187dd2:	f7fd fd3d 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187dd6:	fbb0 f0f4 	udiv	r0, r0, r4
34187dda:	bd10      	pop	{r4, pc}
34187ddc:	f7fd fbc4 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187de0:	fbb0 f0f4 	udiv	r0, r0, r4
34187de4:	f7ff bb62 	b.w	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187de8:	f7fd fd32 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187dec:	fbb0 f0f4 	udiv	r0, r0, r4
34187df0:	f7ff bb5c 	b.w	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187df4:	f7fd fd2c 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187df8:	fbb0 f0f4 	udiv	r0, r0, r4
34187dfc:	bd10      	pop	{r4, pc}
34187dfe:	f7fd fbb3 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187e02:	fbb0 f0f4 	udiv	r0, r0, r4
34187e06:	bd10      	pop	{r4, pc}
34187e08:	f7fd fbae 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187e0c:	fbb0 f0f4 	udiv	r0, r0, r4
34187e10:	bd10      	pop	{r4, pc}
34187e12:	f7fd fba9 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187e16:	fbb0 f0f4 	udiv	r0, r0, r4
34187e1a:	bd10      	pop	{r4, pc}
34187e1c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187e20:	d17f      	bne.n	34187f22 <HAL_RCCEx_GetPeriphCLKFreq+0x10ca>
34187e22:	f7fd fdcf 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187e26:	fbb0 f0f4 	udiv	r0, r0, r4
34187e2a:	bd10      	pop	{r4, pc}
34187e2c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187e30:	d173      	bne.n	34187f1a <HAL_RCCEx_GetPeriphCLKFreq+0x10c2>
34187e32:	f7fd fdc7 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187e36:	fbb0 f0f4 	udiv	r0, r0, r4
34187e3a:	bd10      	pop	{r4, pc}
34187e3c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187e40:	d171      	bne.n	34187f26 <HAL_RCCEx_GetPeriphCLKFreq+0x10ce>
34187e42:	f7fd fdbf 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187e46:	fbb0 f0f4 	udiv	r0, r0, r4
34187e4a:	bd10      	pop	{r4, pc}
34187e4c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187e50:	d165      	bne.n	34187f1e <HAL_RCCEx_GetPeriphCLKFreq+0x10c6>
34187e52:	f7fd fdb7 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187e56:	fbb0 f0f4 	udiv	r0, r0, r4
34187e5a:	bd10      	pop	{r4, pc}
34187e5c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187e60:	d159      	bne.n	34187f16 <HAL_RCCEx_GetPeriphCLKFreq+0x10be>
34187e62:	f7fd fdaf 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187e66:	fbb0 f0f4 	udiv	r0, r0, r4
34187e6a:	bd10      	pop	{r4, pc}
34187e6c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187e70:	d15b      	bne.n	34187f2a <HAL_RCCEx_GetPeriphCLKFreq+0x10d2>
34187e72:	f7fd fda7 	bl	341859c4 <HAL_RCCEx_GetPLL4CLKFreq>
34187e76:	fbb0 f0f4 	udiv	r0, r0, r4
34187e7a:	bd10      	pop	{r4, pc}
34187e7c:	2000      	movs	r0, #0
34187e7e:	bd10      	pop	{r4, pc}
34187e80:	f7fd fb72 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187e84:	fbb0 f0f4 	udiv	r0, r0, r4
34187e88:	bd10      	pop	{r4, pc}
34187e8a:	2000      	movs	r0, #0
34187e8c:	bd10      	pop	{r4, pc}
34187e8e:	f7fd fb6b 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187e92:	fbb0 f0f4 	udiv	r0, r0, r4
34187e96:	bd10      	pop	{r4, pc}
34187e98:	f7fd fcda 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187e9c:	fbb0 f0f4 	udiv	r0, r0, r4
34187ea0:	bd10      	pop	{r4, pc}
34187ea2:	f7fd fcd5 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187ea6:	fbb0 f0f4 	udiv	r0, r0, r4
34187eaa:	bd10      	pop	{r4, pc}
34187eac:	2000      	movs	r0, #0
34187eae:	bd10      	pop	{r4, pc}
34187eb0:	2000      	movs	r0, #0
34187eb2:	bd10      	pop	{r4, pc}
34187eb4:	f7fd fccc 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187eb8:	fbb0 f0f4 	udiv	r0, r0, r4
34187ebc:	bd10      	pop	{r4, pc}
34187ebe:	2000      	movs	r0, #0
34187ec0:	bd10      	pop	{r4, pc}
34187ec2:	2000      	movs	r0, #0
34187ec4:	bd10      	pop	{r4, pc}
34187ec6:	f7fd fcc3 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187eca:	fbb0 f0f4 	udiv	r0, r0, r4
34187ece:	bd10      	pop	{r4, pc}
34187ed0:	f7fd fcbe 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187ed4:	fbb0 f0f4 	udiv	r0, r0, r4
34187ed8:	bd10      	pop	{r4, pc}
34187eda:	f7fd fcb9 	bl	34185850 <HAL_RCCEx_GetPLL3CLKFreq>
34187ede:	fbb0 f0f4 	udiv	r0, r0, r4
34187ee2:	bd10      	pop	{r4, pc}
34187ee4:	f7fd fb40 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187ee8:	fbb0 f0f4 	udiv	r0, r0, r4
34187eec:	bd10      	pop	{r4, pc}
34187eee:	2000      	movs	r0, #0
34187ef0:	f7ff bba5 	b.w	3418763e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187ef4:	2000      	movs	r0, #0
34187ef6:	bd10      	pop	{r4, pc}
34187ef8:	f7fd fb36 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187efc:	fbb0 f0f4 	udiv	r0, r0, r4
34187f00:	bd10      	pop	{r4, pc}
34187f02:	f7fd fb31 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187f06:	fbb0 f0f4 	udiv	r0, r0, r4
34187f0a:	bd10      	pop	{r4, pc}
34187f0c:	f7fd fb2c 	bl	34185568 <HAL_RCCEx_GetPLL1CLKFreq>
34187f10:	fbb0 f0f4 	udiv	r0, r0, r4
34187f14:	bd10      	pop	{r4, pc}
34187f16:	2000      	movs	r0, #0
34187f18:	bd10      	pop	{r4, pc}
34187f1a:	2000      	movs	r0, #0
34187f1c:	bd10      	pop	{r4, pc}
34187f1e:	2000      	movs	r0, #0
34187f20:	bd10      	pop	{r4, pc}
34187f22:	2000      	movs	r0, #0
34187f24:	bd10      	pop	{r4, pc}
34187f26:	2000      	movs	r0, #0
34187f28:	bd10      	pop	{r4, pc}
34187f2a:	2000      	movs	r0, #0
34187f2c:	bd10      	pop	{r4, pc}
34187f2e:	f7fb fa97 	bl	34183460 <HAL_RCC_GetSysClockFreq>
34187f32:	4b06      	ldr	r3, [pc, #24]	@ (34187f4c <HAL_RCCEx_GetPeriphCLKFreq+0x10f4>)
34187f34:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187f36:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187f3a:	40d8      	lsrs	r0, r3
34187f3c:	bd10      	pop	{r4, pc}
34187f3e:	bf00      	nop
34187f40:	00bb8000 	.word	0x00bb8000
34187f44:	02dc6c00 	.word	0x02dc6c00
34187f48:	003d0900 	.word	0x003d0900
34187f4c:	56028000 	.word	0x56028000

34187f50 <HAL_UART_Transmit>:
34187f50:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34187f54:	4698      	mov	r8, r3
34187f56:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
34187f5a:	2b20      	cmp	r3, #32
34187f5c:	d16d      	bne.n	3418803a <HAL_UART_Transmit+0xea>
34187f5e:	460f      	mov	r7, r1
34187f60:	b109      	cbz	r1, 34187f66 <HAL_UART_Transmit+0x16>
34187f62:	4616      	mov	r6, r2
34187f64:	b912      	cbnz	r2, 34187f6c <HAL_UART_Transmit+0x1c>
34187f66:	2001      	movs	r0, #1
34187f68:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34187f6c:	2321      	movs	r3, #33	@ 0x21
34187f6e:	f04f 0900 	mov.w	r9, #0
34187f72:	4604      	mov	r4, r0
34187f74:	f8c0 9090 	str.w	r9, [r0, #144]	@ 0x90
34187f78:	f8c0 3088 	str.w	r3, [r0, #136]	@ 0x88
34187f7c:	f7fa f80c 	bl	34181f98 <HAL_GetTick>
34187f80:	68a3      	ldr	r3, [r4, #8]
34187f82:	f8a4 6054 	strh.w	r6, [r4, #84]	@ 0x54
34187f86:	f5b3 5f80 	cmp.w	r3, #4096	@ 0x1000
34187f8a:	f8a4 6056 	strh.w	r6, [r4, #86]	@ 0x56
34187f8e:	4605      	mov	r5, r0
34187f90:	464e      	mov	r6, r9
34187f92:	d055      	beq.n	34188040 <HAL_UART_Transmit+0xf0>
34187f94:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187f98:	6823      	ldr	r3, [r4, #0]
34187f9a:	b292      	uxth	r2, r2
34187f9c:	b342      	cbz	r2, 34187ff0 <HAL_UART_Transmit+0xa0>
34187f9e:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34187fa2:	d03d      	beq.n	34188020 <HAL_UART_Transmit+0xd0>
34187fa4:	f1b8 0f00 	cmp.w	r8, #0
34187fa8:	d057      	beq.n	3418805a <HAL_UART_Transmit+0x10a>
34187faa:	69da      	ldr	r2, [r3, #28]
34187fac:	0612      	lsls	r2, r2, #24
34187fae:	d409      	bmi.n	34187fc4 <HAL_UART_Transmit+0x74>
34187fb0:	f7f9 fff2 	bl	34181f98 <HAL_GetTick>
34187fb4:	1b40      	subs	r0, r0, r5
34187fb6:	4580      	cmp	r8, r0
34187fb8:	d354      	bcc.n	34188064 <HAL_UART_Transmit+0x114>
34187fba:	6823      	ldr	r3, [r4, #0]
34187fbc:	681a      	ldr	r2, [r3, #0]
34187fbe:	69da      	ldr	r2, [r3, #28]
34187fc0:	0612      	lsls	r2, r2, #24
34187fc2:	d5f5      	bpl.n	34187fb0 <HAL_UART_Transmit+0x60>
34187fc4:	2f00      	cmp	r7, #0
34187fc6:	d032      	beq.n	3418802e <HAL_UART_Transmit+0xde>
34187fc8:	f817 2b01 	ldrb.w	r2, [r7], #1
34187fcc:	629a      	str	r2, [r3, #40]	@ 0x28
34187fce:	f8d4 2088 	ldr.w	r2, [r4, #136]	@ 0x88
34187fd2:	f002 0221 	and.w	r2, r2, #33	@ 0x21
34187fd6:	2a21      	cmp	r2, #33	@ 0x21
34187fd8:	d1c5      	bne.n	34187f66 <HAL_UART_Transmit+0x16>
34187fda:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187fde:	3a01      	subs	r2, #1
34187fe0:	b292      	uxth	r2, r2
34187fe2:	f8a4 2056 	strh.w	r2, [r4, #86]	@ 0x56
34187fe6:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187fea:	b292      	uxth	r2, r2
34187fec:	2a00      	cmp	r2, #0
34187fee:	d1d6      	bne.n	34187f9e <HAL_UART_Transmit+0x4e>
34187ff0:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34187ff4:	d02a      	beq.n	3418804c <HAL_UART_Transmit+0xfc>
34187ff6:	f1b8 0f00 	cmp.w	r8, #0
34187ffa:	d039      	beq.n	34188070 <HAL_UART_Transmit+0x120>
34187ffc:	69db      	ldr	r3, [r3, #28]
34187ffe:	0659      	lsls	r1, r3, #25
34188000:	d409      	bmi.n	34188016 <HAL_UART_Transmit+0xc6>
34188002:	f7f9 ffc9 	bl	34181f98 <HAL_GetTick>
34188006:	1b43      	subs	r3, r0, r5
34188008:	4598      	cmp	r8, r3
3418800a:	d32b      	bcc.n	34188064 <HAL_UART_Transmit+0x114>
3418800c:	6823      	ldr	r3, [r4, #0]
3418800e:	681a      	ldr	r2, [r3, #0]
34188010:	69db      	ldr	r3, [r3, #28]
34188012:	0659      	lsls	r1, r3, #25
34188014:	d5f5      	bpl.n	34188002 <HAL_UART_Transmit+0xb2>
34188016:	2320      	movs	r3, #32
34188018:	2000      	movs	r0, #0
3418801a:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
3418801e:	e7a3      	b.n	34187f68 <HAL_UART_Transmit+0x18>
34188020:	69da      	ldr	r2, [r3, #28]
34188022:	0610      	lsls	r0, r2, #24
34188024:	d4ce      	bmi.n	34187fc4 <HAL_UART_Transmit+0x74>
34188026:	69da      	ldr	r2, [r3, #28]
34188028:	0610      	lsls	r0, r2, #24
3418802a:	d5f9      	bpl.n	34188020 <HAL_UART_Transmit+0xd0>
3418802c:	e7ca      	b.n	34187fc4 <HAL_UART_Transmit+0x74>
3418802e:	f836 2b02 	ldrh.w	r2, [r6], #2
34188032:	f3c2 0208 	ubfx	r2, r2, #0, #9
34188036:	629a      	str	r2, [r3, #40]	@ 0x28
34188038:	e7c9      	b.n	34187fce <HAL_UART_Transmit+0x7e>
3418803a:	2002      	movs	r0, #2
3418803c:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34188040:	6923      	ldr	r3, [r4, #16]
34188042:	2b00      	cmp	r3, #0
34188044:	d1a6      	bne.n	34187f94 <HAL_UART_Transmit+0x44>
34188046:	463e      	mov	r6, r7
34188048:	461f      	mov	r7, r3
3418804a:	e7a3      	b.n	34187f94 <HAL_UART_Transmit+0x44>
3418804c:	69da      	ldr	r2, [r3, #28]
3418804e:	0652      	lsls	r2, r2, #25
34188050:	d4e1      	bmi.n	34188016 <HAL_UART_Transmit+0xc6>
34188052:	69da      	ldr	r2, [r3, #28]
34188054:	0652      	lsls	r2, r2, #25
34188056:	d4de      	bmi.n	34188016 <HAL_UART_Transmit+0xc6>
34188058:	e7f8      	b.n	3418804c <HAL_UART_Transmit+0xfc>
3418805a:	69da      	ldr	r2, [r3, #28]
3418805c:	0611      	lsls	r1, r2, #24
3418805e:	d4b1      	bmi.n	34187fc4 <HAL_UART_Transmit+0x74>
34188060:	f7f9 ff9a 	bl	34181f98 <HAL_GetTick>
34188064:	2320      	movs	r3, #32
34188066:	2003      	movs	r0, #3
34188068:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
3418806c:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34188070:	69db      	ldr	r3, [r3, #28]
34188072:	065b      	lsls	r3, r3, #25
34188074:	d5f4      	bpl.n	34188060 <HAL_UART_Transmit+0x110>
34188076:	e7ce      	b.n	34188016 <HAL_UART_Transmit+0xc6>

34188078 <UART_AdvFeatureConfig>:
34188078:	6a83      	ldr	r3, [r0, #40]	@ 0x28
3418807a:	b410      	push	{r4}
3418807c:	071a      	lsls	r2, r3, #28
3418807e:	d506      	bpl.n	3418808e <UART_AdvFeatureConfig+0x16>
34188080:	6801      	ldr	r1, [r0, #0]
34188082:	6b84      	ldr	r4, [r0, #56]	@ 0x38
34188084:	684a      	ldr	r2, [r1, #4]
34188086:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
3418808a:	4322      	orrs	r2, r4
3418808c:	604a      	str	r2, [r1, #4]
3418808e:	07dc      	lsls	r4, r3, #31
34188090:	d506      	bpl.n	341880a0 <UART_AdvFeatureConfig+0x28>
34188092:	6801      	ldr	r1, [r0, #0]
34188094:	6ac4      	ldr	r4, [r0, #44]	@ 0x2c
34188096:	684a      	ldr	r2, [r1, #4]
34188098:	f422 3200 	bic.w	r2, r2, #131072	@ 0x20000
3418809c:	4322      	orrs	r2, r4
3418809e:	604a      	str	r2, [r1, #4]
341880a0:	0799      	lsls	r1, r3, #30
341880a2:	d506      	bpl.n	341880b2 <UART_AdvFeatureConfig+0x3a>
341880a4:	6801      	ldr	r1, [r0, #0]
341880a6:	6b04      	ldr	r4, [r0, #48]	@ 0x30
341880a8:	684a      	ldr	r2, [r1, #4]
341880aa:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
341880ae:	4322      	orrs	r2, r4
341880b0:	604a      	str	r2, [r1, #4]
341880b2:	075a      	lsls	r2, r3, #29
341880b4:	d506      	bpl.n	341880c4 <UART_AdvFeatureConfig+0x4c>
341880b6:	6801      	ldr	r1, [r0, #0]
341880b8:	6b44      	ldr	r4, [r0, #52]	@ 0x34
341880ba:	684a      	ldr	r2, [r1, #4]
341880bc:	f422 2280 	bic.w	r2, r2, #262144	@ 0x40000
341880c0:	4322      	orrs	r2, r4
341880c2:	604a      	str	r2, [r1, #4]
341880c4:	06dc      	lsls	r4, r3, #27
341880c6:	d506      	bpl.n	341880d6 <UART_AdvFeatureConfig+0x5e>
341880c8:	6801      	ldr	r1, [r0, #0]
341880ca:	6bc4      	ldr	r4, [r0, #60]	@ 0x3c
341880cc:	688a      	ldr	r2, [r1, #8]
341880ce:	f422 5280 	bic.w	r2, r2, #4096	@ 0x1000
341880d2:	4322      	orrs	r2, r4
341880d4:	608a      	str	r2, [r1, #8]
341880d6:	0699      	lsls	r1, r3, #26
341880d8:	d506      	bpl.n	341880e8 <UART_AdvFeatureConfig+0x70>
341880da:	6801      	ldr	r1, [r0, #0]
341880dc:	6c04      	ldr	r4, [r0, #64]	@ 0x40
341880de:	688a      	ldr	r2, [r1, #8]
341880e0:	f422 5200 	bic.w	r2, r2, #8192	@ 0x2000
341880e4:	4322      	orrs	r2, r4
341880e6:	608a      	str	r2, [r1, #8]
341880e8:	065a      	lsls	r2, r3, #25
341880ea:	d50a      	bpl.n	34188102 <UART_AdvFeatureConfig+0x8a>
341880ec:	6801      	ldr	r1, [r0, #0]
341880ee:	6c44      	ldr	r4, [r0, #68]	@ 0x44
341880f0:	684a      	ldr	r2, [r1, #4]
341880f2:	f5b4 1f80 	cmp.w	r4, #1048576	@ 0x100000
341880f6:	f422 1280 	bic.w	r2, r2, #1048576	@ 0x100000
341880fa:	ea42 0204 	orr.w	r2, r2, r4
341880fe:	604a      	str	r2, [r1, #4]
34188100:	d00b      	beq.n	3418811a <UART_AdvFeatureConfig+0xa2>
34188102:	061b      	lsls	r3, r3, #24
34188104:	d506      	bpl.n	34188114 <UART_AdvFeatureConfig+0x9c>
34188106:	6802      	ldr	r2, [r0, #0]
34188108:	6cc1      	ldr	r1, [r0, #76]	@ 0x4c
3418810a:	6853      	ldr	r3, [r2, #4]
3418810c:	f423 2300 	bic.w	r3, r3, #524288	@ 0x80000
34188110:	430b      	orrs	r3, r1
34188112:	6053      	str	r3, [r2, #4]
34188114:	f85d 4b04 	ldr.w	r4, [sp], #4
34188118:	4770      	bx	lr
3418811a:	684a      	ldr	r2, [r1, #4]
3418811c:	6c84      	ldr	r4, [r0, #72]	@ 0x48
3418811e:	f422 02c0 	bic.w	r2, r2, #6291456	@ 0x600000
34188122:	4322      	orrs	r2, r4
34188124:	604a      	str	r2, [r1, #4]
34188126:	e7ec      	b.n	34188102 <UART_AdvFeatureConfig+0x8a>

34188128 <UART_CheckIdleState>:
34188128:	b538      	push	{r3, r4, r5, lr}
3418812a:	2300      	movs	r3, #0
3418812c:	4604      	mov	r4, r0
3418812e:	f8c0 3090 	str.w	r3, [r0, #144]	@ 0x90
34188132:	f7f9 ff31 	bl	34181f98 <HAL_GetTick>
34188136:	6821      	ldr	r1, [r4, #0]
34188138:	4605      	mov	r5, r0
3418813a:	680b      	ldr	r3, [r1, #0]
3418813c:	071b      	lsls	r3, r3, #28
3418813e:	d40f      	bmi.n	34188160 <UART_CheckIdleState+0x38>
34188140:	680b      	ldr	r3, [r1, #0]
34188142:	075a      	lsls	r2, r3, #29
34188144:	d431      	bmi.n	341881aa <UART_CheckIdleState+0x82>
34188146:	2300      	movs	r3, #0
34188148:	2220      	movs	r2, #32
3418814a:	4618      	mov	r0, r3
3418814c:	f8c4 2088 	str.w	r2, [r4, #136]	@ 0x88
34188150:	f8c4 208c 	str.w	r2, [r4, #140]	@ 0x8c
34188154:	66e3      	str	r3, [r4, #108]	@ 0x6c
34188156:	6723      	str	r3, [r4, #112]	@ 0x70
34188158:	2300      	movs	r3, #0
3418815a:	f884 3084 	strb.w	r3, [r4, #132]	@ 0x84
3418815e:	bd38      	pop	{r3, r4, r5, pc}
34188160:	69cb      	ldr	r3, [r1, #28]
34188162:	0298      	lsls	r0, r3, #10
34188164:	d4ec      	bmi.n	34188140 <UART_CheckIdleState+0x18>
34188166:	e00b      	b.n	34188180 <UART_CheckIdleState+0x58>
34188168:	681a      	ldr	r2, [r3, #0]
3418816a:	0752      	lsls	r2, r2, #29
3418816c:	d505      	bpl.n	3418817a <UART_CheckIdleState+0x52>
3418816e:	69da      	ldr	r2, [r3, #28]
34188170:	0710      	lsls	r0, r2, #28
34188172:	d44b      	bmi.n	3418820c <UART_CheckIdleState+0xe4>
34188174:	69da      	ldr	r2, [r3, #28]
34188176:	0512      	lsls	r2, r2, #20
34188178:	d476      	bmi.n	34188268 <UART_CheckIdleState+0x140>
3418817a:	69db      	ldr	r3, [r3, #28]
3418817c:	0298      	lsls	r0, r3, #10
3418817e:	d4df      	bmi.n	34188140 <UART_CheckIdleState+0x18>
34188180:	f7f9 ff0a 	bl	34181f98 <HAL_GetTick>
34188184:	6823      	ldr	r3, [r4, #0]
34188186:	1b42      	subs	r2, r0, r5
34188188:	f1b2 7f00 	cmp.w	r2, #33554432	@ 0x2000000
3418818c:	4619      	mov	r1, r3
3418818e:	d3eb      	bcc.n	34188168 <UART_CheckIdleState+0x40>
34188190:	e853 2f00 	ldrex	r2, [r3]
34188194:	f022 0280 	bic.w	r2, r2, #128	@ 0x80
34188198:	e843 2100 	strex	r1, r2, [r3]
3418819c:	2900      	cmp	r1, #0
3418819e:	d1f7      	bne.n	34188190 <UART_CheckIdleState+0x68>
341881a0:	2320      	movs	r3, #32
341881a2:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
341881a6:	2003      	movs	r0, #3
341881a8:	e7d6      	b.n	34188158 <UART_CheckIdleState+0x30>
341881aa:	69cb      	ldr	r3, [r1, #28]
341881ac:	025b      	lsls	r3, r3, #9
341881ae:	d4ca      	bmi.n	34188146 <UART_CheckIdleState+0x1e>
341881b0:	e00d      	b.n	341881ce <UART_CheckIdleState+0xa6>
341881b2:	681a      	ldr	r2, [r3, #0]
341881b4:	0750      	lsls	r0, r2, #29
341881b6:	d507      	bpl.n	341881c8 <UART_CheckIdleState+0xa0>
341881b8:	69da      	ldr	r2, [r3, #28]
341881ba:	0711      	lsls	r1, r2, #28
341881bc:	f100 8082 	bmi.w	341882c4 <UART_CheckIdleState+0x19c>
341881c0:	69da      	ldr	r2, [r3, #28]
341881c2:	0512      	lsls	r2, r2, #20
341881c4:	f100 80ac 	bmi.w	34188320 <UART_CheckIdleState+0x1f8>
341881c8:	69db      	ldr	r3, [r3, #28]
341881ca:	025b      	lsls	r3, r3, #9
341881cc:	d4bb      	bmi.n	34188146 <UART_CheckIdleState+0x1e>
341881ce:	f7f9 fee3 	bl	34181f98 <HAL_GetTick>
341881d2:	1b43      	subs	r3, r0, r5
341881d4:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
341881d8:	6823      	ldr	r3, [r4, #0]
341881da:	d3ea      	bcc.n	341881b2 <UART_CheckIdleState+0x8a>
341881dc:	e853 2f00 	ldrex	r2, [r3]
341881e0:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341881e4:	e843 2100 	strex	r1, r2, [r3]
341881e8:	2900      	cmp	r1, #0
341881ea:	d1f7      	bne.n	341881dc <UART_CheckIdleState+0xb4>
341881ec:	f103 0208 	add.w	r2, r3, #8
341881f0:	e852 2f00 	ldrex	r2, [r2]
341881f4:	f022 0201 	bic.w	r2, r2, #1
341881f8:	f103 0008 	add.w	r0, r3, #8
341881fc:	e840 2100 	strex	r1, r2, [r0]
34188200:	2900      	cmp	r1, #0
34188202:	d1f3      	bne.n	341881ec <UART_CheckIdleState+0xc4>
34188204:	2320      	movs	r3, #32
34188206:	f8c4 308c 	str.w	r3, [r4, #140]	@ 0x8c
3418820a:	e7cc      	b.n	341881a6 <UART_CheckIdleState+0x7e>
3418820c:	2208      	movs	r2, #8
3418820e:	621a      	str	r2, [r3, #32]
34188210:	e853 2f00 	ldrex	r2, [r3]
34188214:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34188218:	e843 2100 	strex	r1, r2, [r3]
3418821c:	2900      	cmp	r1, #0
3418821e:	d1f7      	bne.n	34188210 <UART_CheckIdleState+0xe8>
34188220:	4856      	ldr	r0, [pc, #344]	@ (3418837c <UART_CheckIdleState+0x254>)
34188222:	f103 0208 	add.w	r2, r3, #8
34188226:	e852 2f00 	ldrex	r2, [r2]
3418822a:	4002      	ands	r2, r0
3418822c:	f103 0508 	add.w	r5, r3, #8
34188230:	e845 2100 	strex	r1, r2, [r5]
34188234:	2900      	cmp	r1, #0
34188236:	d1f4      	bne.n	34188222 <UART_CheckIdleState+0xfa>
34188238:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
3418823a:	2a01      	cmp	r2, #1
3418823c:	d00b      	beq.n	34188256 <UART_CheckIdleState+0x12e>
3418823e:	2200      	movs	r2, #0
34188240:	2020      	movs	r0, #32
34188242:	2108      	movs	r1, #8
34188244:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
34188248:	6762      	str	r2, [r4, #116]	@ 0x74
3418824a:	66e2      	str	r2, [r4, #108]	@ 0x6c
3418824c:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34188250:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34188254:	e79c      	b.n	34188190 <UART_CheckIdleState+0x68>
34188256:	e853 2f00 	ldrex	r2, [r3]
3418825a:	f022 0210 	bic.w	r2, r2, #16
3418825e:	e843 2100 	strex	r1, r2, [r3]
34188262:	2900      	cmp	r1, #0
34188264:	d1f7      	bne.n	34188256 <UART_CheckIdleState+0x12e>
34188266:	e7ea      	b.n	3418823e <UART_CheckIdleState+0x116>
34188268:	f44f 6200 	mov.w	r2, #2048	@ 0x800
3418826c:	621a      	str	r2, [r3, #32]
3418826e:	e853 2f00 	ldrex	r2, [r3]
34188272:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34188276:	e843 2100 	strex	r1, r2, [r3]
3418827a:	2900      	cmp	r1, #0
3418827c:	d1f7      	bne.n	3418826e <UART_CheckIdleState+0x146>
3418827e:	483f      	ldr	r0, [pc, #252]	@ (3418837c <UART_CheckIdleState+0x254>)
34188280:	f103 0208 	add.w	r2, r3, #8
34188284:	e852 2f00 	ldrex	r2, [r2]
34188288:	4002      	ands	r2, r0
3418828a:	f103 0508 	add.w	r5, r3, #8
3418828e:	e845 2100 	strex	r1, r2, [r5]
34188292:	2900      	cmp	r1, #0
34188294:	d1f4      	bne.n	34188280 <UART_CheckIdleState+0x158>
34188296:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34188298:	2a01      	cmp	r2, #1
3418829a:	d00a      	beq.n	341882b2 <UART_CheckIdleState+0x18a>
3418829c:	2200      	movs	r2, #0
3418829e:	2120      	movs	r1, #32
341882a0:	6762      	str	r2, [r4, #116]	@ 0x74
341882a2:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
341882a6:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
341882aa:	66e2      	str	r2, [r4, #108]	@ 0x6c
341882ac:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
341882b0:	e76e      	b.n	34188190 <UART_CheckIdleState+0x68>
341882b2:	e853 2f00 	ldrex	r2, [r3]
341882b6:	f022 0210 	bic.w	r2, r2, #16
341882ba:	e843 2100 	strex	r1, r2, [r3]
341882be:	2900      	cmp	r1, #0
341882c0:	d1f7      	bne.n	341882b2 <UART_CheckIdleState+0x18a>
341882c2:	e7eb      	b.n	3418829c <UART_CheckIdleState+0x174>
341882c4:	2208      	movs	r2, #8
341882c6:	621a      	str	r2, [r3, #32]
341882c8:	e853 2f00 	ldrex	r2, [r3]
341882cc:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341882d0:	e843 2100 	strex	r1, r2, [r3]
341882d4:	2900      	cmp	r1, #0
341882d6:	d1f7      	bne.n	341882c8 <UART_CheckIdleState+0x1a0>
341882d8:	4828      	ldr	r0, [pc, #160]	@ (3418837c <UART_CheckIdleState+0x254>)
341882da:	f103 0208 	add.w	r2, r3, #8
341882de:	e852 2f00 	ldrex	r2, [r2]
341882e2:	4002      	ands	r2, r0
341882e4:	f103 0508 	add.w	r5, r3, #8
341882e8:	e845 2100 	strex	r1, r2, [r5]
341882ec:	2900      	cmp	r1, #0
341882ee:	d1f4      	bne.n	341882da <UART_CheckIdleState+0x1b2>
341882f0:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
341882f2:	2a01      	cmp	r2, #1
341882f4:	d00b      	beq.n	3418830e <UART_CheckIdleState+0x1e6>
341882f6:	2200      	movs	r2, #0
341882f8:	2020      	movs	r0, #32
341882fa:	2108      	movs	r1, #8
341882fc:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
34188300:	6762      	str	r2, [r4, #116]	@ 0x74
34188302:	66e2      	str	r2, [r4, #108]	@ 0x6c
34188304:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34188308:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
3418830c:	e766      	b.n	341881dc <UART_CheckIdleState+0xb4>
3418830e:	e853 2f00 	ldrex	r2, [r3]
34188312:	f022 0210 	bic.w	r2, r2, #16
34188316:	e843 2100 	strex	r1, r2, [r3]
3418831a:	2900      	cmp	r1, #0
3418831c:	d1f7      	bne.n	3418830e <UART_CheckIdleState+0x1e6>
3418831e:	e7ea      	b.n	341882f6 <UART_CheckIdleState+0x1ce>
34188320:	f44f 6200 	mov.w	r2, #2048	@ 0x800
34188324:	621a      	str	r2, [r3, #32]
34188326:	e853 2f00 	ldrex	r2, [r3]
3418832a:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
3418832e:	e843 2100 	strex	r1, r2, [r3]
34188332:	2900      	cmp	r1, #0
34188334:	d1f7      	bne.n	34188326 <UART_CheckIdleState+0x1fe>
34188336:	4811      	ldr	r0, [pc, #68]	@ (3418837c <UART_CheckIdleState+0x254>)
34188338:	f103 0208 	add.w	r2, r3, #8
3418833c:	e852 2f00 	ldrex	r2, [r2]
34188340:	4002      	ands	r2, r0
34188342:	f103 0508 	add.w	r5, r3, #8
34188346:	e845 2100 	strex	r1, r2, [r5]
3418834a:	2900      	cmp	r1, #0
3418834c:	d1f4      	bne.n	34188338 <UART_CheckIdleState+0x210>
3418834e:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34188350:	2a01      	cmp	r2, #1
34188352:	d00a      	beq.n	3418836a <UART_CheckIdleState+0x242>
34188354:	2200      	movs	r2, #0
34188356:	2120      	movs	r1, #32
34188358:	6762      	str	r2, [r4, #116]	@ 0x74
3418835a:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
3418835e:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34188362:	66e2      	str	r2, [r4, #108]	@ 0x6c
34188364:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34188368:	e738      	b.n	341881dc <UART_CheckIdleState+0xb4>
3418836a:	e853 2f00 	ldrex	r2, [r3]
3418836e:	f022 0210 	bic.w	r2, r2, #16
34188372:	e843 2100 	strex	r1, r2, [r3]
34188376:	2900      	cmp	r1, #0
34188378:	d1f7      	bne.n	3418836a <UART_CheckIdleState+0x242>
3418837a:	e7eb      	b.n	34188354 <UART_CheckIdleState+0x22c>
3418837c:	effffffe 	.word	0xeffffffe

34188380 <HAL_UART_Init>:
34188380:	2800      	cmp	r0, #0
34188382:	f000 80e2 	beq.w	3418854a <HAL_UART_Init+0x1ca>
34188386:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
3418838a:	b570      	push	{r4, r5, r6, lr}
3418838c:	4604      	mov	r4, r0
3418838e:	2b00      	cmp	r3, #0
34188390:	d061      	beq.n	34188456 <HAL_UART_Init+0xd6>
34188392:	2324      	movs	r3, #36	@ 0x24
34188394:	6825      	ldr	r5, [r4, #0]
34188396:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
3418839a:	682b      	ldr	r3, [r5, #0]
3418839c:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
3418839e:	f023 0301 	bic.w	r3, r3, #1
341883a2:	602b      	str	r3, [r5, #0]
341883a4:	2a00      	cmp	r2, #0
341883a6:	d152      	bne.n	3418844e <HAL_UART_Init+0xce>
341883a8:	6926      	ldr	r6, [r4, #16]
341883aa:	68a3      	ldr	r3, [r4, #8]
341883ac:	6961      	ldr	r1, [r4, #20]
341883ae:	4333      	orrs	r3, r6
341883b0:	6828      	ldr	r0, [r5, #0]
341883b2:	69e2      	ldr	r2, [r4, #28]
341883b4:	430b      	orrs	r3, r1
341883b6:	499a      	ldr	r1, [pc, #616]	@ (34188620 <HAL_UART_Init+0x2a0>)
341883b8:	4313      	orrs	r3, r2
341883ba:	4001      	ands	r1, r0
341883bc:	430b      	orrs	r3, r1
341883be:	602b      	str	r3, [r5, #0]
341883c0:	686b      	ldr	r3, [r5, #4]
341883c2:	68e0      	ldr	r0, [r4, #12]
341883c4:	4997      	ldr	r1, [pc, #604]	@ (34188624 <HAL_UART_Init+0x2a4>)
341883c6:	f423 5340 	bic.w	r3, r3, #12288	@ 0x3000
341883ca:	4303      	orrs	r3, r0
341883cc:	428d      	cmp	r5, r1
341883ce:	606b      	str	r3, [r5, #4]
341883d0:	6a66      	ldr	r6, [r4, #36]	@ 0x24
341883d2:	69a3      	ldr	r3, [r4, #24]
341883d4:	f000 8113 	beq.w	341885fe <HAL_UART_Init+0x27e>
341883d8:	f101 4170 	add.w	r1, r1, #4026531840	@ 0xf0000000
341883dc:	428d      	cmp	r5, r1
341883de:	f000 80b9 	beq.w	34188554 <HAL_UART_Init+0x1d4>
341883e2:	68a9      	ldr	r1, [r5, #8]
341883e4:	6a20      	ldr	r0, [r4, #32]
341883e6:	f021 416e 	bic.w	r1, r1, #3992977408	@ 0xee000000
341883ea:	f421 6130 	bic.w	r1, r1, #2816	@ 0xb00
341883ee:	4303      	orrs	r3, r0
341883f0:	430b      	orrs	r3, r1
341883f2:	60ab      	str	r3, [r5, #8]
341883f4:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
341883f6:	498c      	ldr	r1, [pc, #560]	@ (34188628 <HAL_UART_Init+0x2a8>)
341883f8:	f023 030f 	bic.w	r3, r3, #15
341883fc:	4333      	orrs	r3, r6
341883fe:	428d      	cmp	r5, r1
34188400:	62eb      	str	r3, [r5, #44]	@ 0x2c
34188402:	d02d      	beq.n	34188460 <HAL_UART_Init+0xe0>
34188404:	4b89      	ldr	r3, [pc, #548]	@ (3418862c <HAL_UART_Init+0x2ac>)
34188406:	429d      	cmp	r5, r3
34188408:	d065      	beq.n	341884d6 <HAL_UART_Init+0x156>
3418840a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418840e:	429d      	cmp	r5, r3
34188410:	f000 8098 	beq.w	34188544 <HAL_UART_Init+0x1c4>
34188414:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34188418:	429d      	cmp	r5, r3
3418841a:	f000 8088 	beq.w	3418852e <HAL_UART_Init+0x1ae>
3418841e:	f1b5 2f50 	cmp.w	r5, #1342197760	@ 0x50005000
34188422:	f000 8094 	beq.w	3418854e <HAL_UART_Init+0x1ce>
34188426:	4b82      	ldr	r3, [pc, #520]	@ (34188630 <HAL_UART_Init+0x2b0>)
34188428:	429d      	cmp	r5, r3
3418842a:	f000 80da 	beq.w	341885e2 <HAL_UART_Init+0x262>
3418842e:	4b81      	ldr	r3, [pc, #516]	@ (34188634 <HAL_UART_Init+0x2b4>)
34188430:	429d      	cmp	r5, r3
34188432:	f000 80cc 	beq.w	341885ce <HAL_UART_Init+0x24e>
34188436:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418843a:	429d      	cmp	r5, r3
3418843c:	f000 80d4 	beq.w	341885e8 <HAL_UART_Init+0x268>
34188440:	4b7d      	ldr	r3, [pc, #500]	@ (34188638 <HAL_UART_Init+0x2b8>)
34188442:	429d      	cmp	r5, r3
34188444:	f040 80d3 	bne.w	341885ee <HAL_UART_Init+0x26e>
34188448:	f44f 3180 	mov.w	r1, #65536	@ 0x10000
3418844c:	e00a      	b.n	34188464 <HAL_UART_Init+0xe4>
3418844e:	4620      	mov	r0, r4
34188450:	f7ff fe12 	bl	34188078 <UART_AdvFeatureConfig>
34188454:	e7a8      	b.n	341883a8 <HAL_UART_Init+0x28>
34188456:	f880 3084 	strb.w	r3, [r0, #132]	@ 0x84
3418845a:	f000 f9dd 	bl	34188818 <HAL_UART_MspInit>
3418845e:	e798      	b.n	34188392 <HAL_UART_Init+0x12>
34188460:	f44f 7180 	mov.w	r1, #256	@ 0x100
34188464:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34188468:	f04f 0000 	mov.w	r0, #0
3418846c:	d03a      	beq.n	341884e4 <HAL_UART_Init+0x164>
3418846e:	f7fe fcf3 	bl	34186e58 <HAL_RCCEx_GetPeriphCLKFreq>
34188472:	b1c8      	cbz	r0, 341884a8 <HAL_UART_Init+0x128>
34188474:	4a71      	ldr	r2, [pc, #452]	@ (3418863c <HAL_UART_Init+0x2bc>)
34188476:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34188478:	6863      	ldr	r3, [r4, #4]
3418847a:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
3418847e:	f64f 72ef 	movw	r2, #65519	@ 0xffef
34188482:	fbb0 f0f1 	udiv	r0, r0, r1
34188486:	eb00 0053 	add.w	r0, r0, r3, lsr #1
3418848a:	fbb0 f0f3 	udiv	r0, r0, r3
3418848e:	f1a0 0310 	sub.w	r3, r0, #16
34188492:	4293      	cmp	r3, r2
34188494:	d84e      	bhi.n	34188534 <HAL_UART_Init+0x1b4>
34188496:	2200      	movs	r2, #0
34188498:	f04f 1101 	mov.w	r1, #65537	@ 0x10001
3418849c:	6823      	ldr	r3, [r4, #0]
3418849e:	60d8      	str	r0, [r3, #12]
341884a0:	6762      	str	r2, [r4, #116]	@ 0x74
341884a2:	66a1      	str	r1, [r4, #104]	@ 0x68
341884a4:	67a2      	str	r2, [r4, #120]	@ 0x78
341884a6:	e005      	b.n	341884b4 <HAL_UART_Init+0x134>
341884a8:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
341884ac:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
341884b0:	6823      	ldr	r3, [r4, #0]
341884b2:	66a2      	str	r2, [r4, #104]	@ 0x68
341884b4:	685a      	ldr	r2, [r3, #4]
341884b6:	4620      	mov	r0, r4
341884b8:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
341884bc:	f422 4290 	bic.w	r2, r2, #18432	@ 0x4800
341884c0:	605a      	str	r2, [r3, #4]
341884c2:	689a      	ldr	r2, [r3, #8]
341884c4:	f022 022a 	bic.w	r2, r2, #42	@ 0x2a
341884c8:	609a      	str	r2, [r3, #8]
341884ca:	681a      	ldr	r2, [r3, #0]
341884cc:	f042 0201 	orr.w	r2, r2, #1
341884d0:	601a      	str	r2, [r3, #0]
341884d2:	f7ff be29 	b.w	34188128 <UART_CheckIdleState>
341884d6:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
341884da:	f44f 7100 	mov.w	r1, #512	@ 0x200
341884de:	f04f 0000 	mov.w	r0, #0
341884e2:	d1c4      	bne.n	3418846e <HAL_UART_Init+0xee>
341884e4:	f7fe fcb8 	bl	34186e58 <HAL_RCCEx_GetPeriphCLKFreq>
341884e8:	2800      	cmp	r0, #0
341884ea:	d0dd      	beq.n	341884a8 <HAL_UART_Init+0x128>
341884ec:	4a53      	ldr	r2, [pc, #332]	@ (3418863c <HAL_UART_Init+0x2bc>)
341884ee:	6a61      	ldr	r1, [r4, #36]	@ 0x24
341884f0:	6863      	ldr	r3, [r4, #4]
341884f2:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
341884f6:	085a      	lsrs	r2, r3, #1
341884f8:	fbb0 f0f1 	udiv	r0, r0, r1
341884fc:	eb02 0240 	add.w	r2, r2, r0, lsl #1
34188500:	fbb2 f2f3 	udiv	r2, r2, r3
34188504:	f64f 71ef 	movw	r1, #65519	@ 0xffef
34188508:	f1a2 0310 	sub.w	r3, r2, #16
3418850c:	428b      	cmp	r3, r1
3418850e:	d811      	bhi.n	34188534 <HAL_UART_Init+0x1b4>
34188510:	2000      	movs	r0, #0
34188512:	f04f 1501 	mov.w	r5, #65537	@ 0x10001
34188516:	f022 010f 	bic.w	r1, r2, #15
3418851a:	6823      	ldr	r3, [r4, #0]
3418851c:	b289      	uxth	r1, r1
3418851e:	f3c2 0242 	ubfx	r2, r2, #1, #3
34188522:	430a      	orrs	r2, r1
34188524:	60da      	str	r2, [r3, #12]
34188526:	6760      	str	r0, [r4, #116]	@ 0x74
34188528:	66a5      	str	r5, [r4, #104]	@ 0x68
3418852a:	67a0      	str	r0, [r4, #120]	@ 0x78
3418852c:	e7c2      	b.n	341884b4 <HAL_UART_Init+0x134>
3418852e:	f44f 6100 	mov.w	r1, #2048	@ 0x800
34188532:	e797      	b.n	34188464 <HAL_UART_Init+0xe4>
34188534:	2300      	movs	r3, #0
34188536:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
3418853a:	2001      	movs	r0, #1
3418853c:	6763      	str	r3, [r4, #116]	@ 0x74
3418853e:	66a2      	str	r2, [r4, #104]	@ 0x68
34188540:	67a3      	str	r3, [r4, #120]	@ 0x78
34188542:	bd70      	pop	{r4, r5, r6, pc}
34188544:	f44f 6180 	mov.w	r1, #1024	@ 0x400
34188548:	e78c      	b.n	34188464 <HAL_UART_Init+0xe4>
3418854a:	2001      	movs	r0, #1
3418854c:	4770      	bx	lr
3418854e:	f44f 5180 	mov.w	r1, #4096	@ 0x1000
34188552:	e787      	b.n	34188464 <HAL_UART_Init+0xe4>
34188554:	2000      	movs	r0, #0
34188556:	2100      	movs	r1, #0
34188558:	68aa      	ldr	r2, [r5, #8]
3418855a:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
3418855e:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
34188562:	431a      	orrs	r2, r3
34188564:	60aa      	str	r2, [r5, #8]
34188566:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34188568:	f023 030f 	bic.w	r3, r3, #15
3418856c:	4333      	orrs	r3, r6
3418856e:	62eb      	str	r3, [r5, #44]	@ 0x2c
34188570:	f7fe fc72 	bl	34186e58 <HAL_RCCEx_GetPeriphCLKFreq>
34188574:	b370      	cbz	r0, 341885d4 <HAL_UART_Init+0x254>
34188576:	4b31      	ldr	r3, [pc, #196]	@ (3418863c <HAL_UART_Init+0x2bc>)
34188578:	6a62      	ldr	r2, [r4, #36]	@ 0x24
3418857a:	6865      	ldr	r5, [r4, #4]
3418857c:	f833 2012 	ldrh.w	r2, [r3, r2, lsl #1]
34188580:	eb05 0345 	add.w	r3, r5, r5, lsl #1
34188584:	fbb0 f1f2 	udiv	r1, r0, r2
34188588:	4299      	cmp	r1, r3
3418858a:	d3d3      	bcc.n	34188534 <HAL_UART_Init+0x1b4>
3418858c:	ebb1 3f05 	cmp.w	r1, r5, lsl #12
34188590:	d8d0      	bhi.n	34188534 <HAL_UART_Init+0x1b4>
34188592:	2300      	movs	r3, #0
34188594:	4619      	mov	r1, r3
34188596:	f7f8 f8fb 	bl	34180790 <__aeabi_uldivmod>
3418859a:	0869      	lsrs	r1, r5, #1
3418859c:	4603      	mov	r3, r0
3418859e:	f44f 7680 	mov.w	r6, #256	@ 0x100
341885a2:	4608      	mov	r0, r1
341885a4:	2100      	movs	r1, #0
341885a6:	462a      	mov	r2, r5
341885a8:	fbe3 0106 	umlal	r0, r1, r3, r6
341885ac:	2300      	movs	r3, #0
341885ae:	f7f8 f8ef 	bl	34180790 <__aeabi_uldivmod>
341885b2:	4b23      	ldr	r3, [pc, #140]	@ (34188640 <HAL_UART_Init+0x2c0>)
341885b4:	f5a0 7240 	sub.w	r2, r0, #768	@ 0x300
341885b8:	429a      	cmp	r2, r3
341885ba:	d8bb      	bhi.n	34188534 <HAL_UART_Init+0x1b4>
341885bc:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
341885c0:	2100      	movs	r1, #0
341885c2:	6823      	ldr	r3, [r4, #0]
341885c4:	60d8      	str	r0, [r3, #12]
341885c6:	e9c4 111d 	strd	r1, r1, [r4, #116]	@ 0x74
341885ca:	66a2      	str	r2, [r4, #104]	@ 0x68
341885cc:	e772      	b.n	341884b4 <HAL_UART_Init+0x134>
341885ce:	f44f 4180 	mov.w	r1, #16384	@ 0x4000
341885d2:	e747      	b.n	34188464 <HAL_UART_Init+0xe4>
341885d4:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
341885d8:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
341885dc:	6823      	ldr	r3, [r4, #0]
341885de:	66a2      	str	r2, [r4, #104]	@ 0x68
341885e0:	e768      	b.n	341884b4 <HAL_UART_Init+0x134>
341885e2:	f44f 5100 	mov.w	r1, #8192	@ 0x2000
341885e6:	e73d      	b.n	34188464 <HAL_UART_Init+0xe4>
341885e8:	f44f 4100 	mov.w	r1, #32768	@ 0x8000
341885ec:	e73a      	b.n	34188464 <HAL_UART_Init+0xe4>
341885ee:	f501 6140 	add.w	r1, r1, #3072	@ 0xc00
341885f2:	1a69      	subs	r1, r5, r1
341885f4:	fab1 f181 	clz	r1, r1
341885f8:	0949      	lsrs	r1, r1, #5
341885fa:	0449      	lsls	r1, r1, #17
341885fc:	e732      	b.n	34188464 <HAL_UART_Init+0xe4>
341885fe:	68aa      	ldr	r2, [r5, #8]
34188600:	f44f 0000 	mov.w	r0, #8388608	@ 0x800000
34188604:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34188608:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
3418860c:	431a      	orrs	r2, r3
3418860e:	60aa      	str	r2, [r5, #8]
34188610:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34188612:	2100      	movs	r1, #0
34188614:	f023 030f 	bic.w	r3, r3, #15
34188618:	4333      	orrs	r3, r6
3418861a:	62eb      	str	r3, [r5, #44]	@ 0x2c
3418861c:	e7a8      	b.n	34188570 <HAL_UART_Init+0x1f0>
3418861e:	bf00      	nop
34188620:	cfff69f3 	.word	0xcfff69f3
34188624:	56000c00 	.word	0x56000c00
34188628:	52001000 	.word	0x52001000
3418862c:	50004400 	.word	0x50004400
34188630:	52001400 	.word	0x52001400
34188634:	50007800 	.word	0x50007800
34188638:	52001800 	.word	0x52001800
3418863c:	3418c710 	.word	0x3418c710
34188640:	000ffcff 	.word	0x000ffcff

34188644 <HAL_UARTEx_DisableFifoMode>:
34188644:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34188648:	2a01      	cmp	r2, #1
3418864a:	d017      	beq.n	3418867c <HAL_UARTEx_DisableFifoMode+0x38>
3418864c:	4603      	mov	r3, r0
3418864e:	2024      	movs	r0, #36	@ 0x24
34188650:	2100      	movs	r1, #0
34188652:	b430      	push	{r4, r5}
34188654:	2520      	movs	r5, #32
34188656:	681a      	ldr	r2, [r3, #0]
34188658:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
3418865c:	6814      	ldr	r4, [r2, #0]
3418865e:	6810      	ldr	r0, [r2, #0]
34188660:	f024 5400 	bic.w	r4, r4, #536870912	@ 0x20000000
34188664:	f020 0001 	bic.w	r0, r0, #1
34188668:	6010      	str	r0, [r2, #0]
3418866a:	6659      	str	r1, [r3, #100]	@ 0x64
3418866c:	6014      	str	r4, [r2, #0]
3418866e:	f883 1084 	strb.w	r1, [r3, #132]	@ 0x84
34188672:	4608      	mov	r0, r1
34188674:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34188678:	bc30      	pop	{r4, r5}
3418867a:	4770      	bx	lr
3418867c:	2002      	movs	r0, #2
3418867e:	4770      	bx	lr

34188680 <HAL_UARTEx_SetTxFifoThreshold>:
34188680:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34188684:	2a01      	cmp	r2, #1
34188686:	d038      	beq.n	341886fa <HAL_UARTEx_SetTxFifoThreshold+0x7a>
34188688:	4603      	mov	r3, r0
3418868a:	2024      	movs	r0, #36	@ 0x24
3418868c:	681a      	ldr	r2, [r3, #0]
3418868e:	b570      	push	{r4, r5, r6, lr}
34188690:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34188694:	6814      	ldr	r4, [r2, #0]
34188696:	6810      	ldr	r0, [r2, #0]
34188698:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
3418869a:	f020 0001 	bic.w	r0, r0, #1
3418869e:	6010      	str	r0, [r2, #0]
341886a0:	6890      	ldr	r0, [r2, #8]
341886a2:	f020 4060 	bic.w	r0, r0, #3758096384	@ 0xe0000000
341886a6:	4301      	orrs	r1, r0
341886a8:	6091      	str	r1, [r2, #8]
341886aa:	b31d      	cbz	r5, 341886f4 <HAL_UARTEx_SetTxFifoThreshold+0x74>
341886ac:	6891      	ldr	r1, [r2, #8]
341886ae:	6890      	ldr	r0, [r2, #8]
341886b0:	4e13      	ldr	r6, [pc, #76]	@ (34188700 <HAL_UARTEx_SetTxFifoThreshold+0x80>)
341886b2:	4d14      	ldr	r5, [pc, #80]	@ (34188704 <HAL_UARTEx_SetTxFifoThreshold+0x84>)
341886b4:	ea4f 7e50 	mov.w	lr, r0, lsr #29
341886b8:	f3c1 6c42 	ubfx	ip, r1, #25, #3
341886bc:	f816 000e 	ldrb.w	r0, [r6, lr]
341886c0:	f816 100c 	ldrb.w	r1, [r6, ip]
341886c4:	f815 600e 	ldrb.w	r6, [r5, lr]
341886c8:	f815 500c 	ldrb.w	r5, [r5, ip]
341886cc:	0100      	lsls	r0, r0, #4
341886ce:	0109      	lsls	r1, r1, #4
341886d0:	fbb0 f0f6 	udiv	r0, r0, r6
341886d4:	fbb1 f1f5 	udiv	r1, r1, r5
341886d8:	f04f 0c00 	mov.w	ip, #0
341886dc:	2520      	movs	r5, #32
341886de:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
341886e2:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
341886e6:	6014      	str	r4, [r2, #0]
341886e8:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
341886ec:	4660      	mov	r0, ip
341886ee:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
341886f2:	bd70      	pop	{r4, r5, r6, pc}
341886f4:	2101      	movs	r1, #1
341886f6:	4608      	mov	r0, r1
341886f8:	e7ee      	b.n	341886d8 <HAL_UARTEx_SetTxFifoThreshold+0x58>
341886fa:	2002      	movs	r0, #2
341886fc:	4770      	bx	lr
341886fe:	bf00      	nop
34188700:	3418c730 	.word	0x3418c730
34188704:	3418c728 	.word	0x3418c728

34188708 <HAL_UARTEx_SetRxFifoThreshold>:
34188708:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
3418870c:	2a01      	cmp	r2, #1
3418870e:	d038      	beq.n	34188782 <HAL_UARTEx_SetRxFifoThreshold+0x7a>
34188710:	4603      	mov	r3, r0
34188712:	2024      	movs	r0, #36	@ 0x24
34188714:	681a      	ldr	r2, [r3, #0]
34188716:	b570      	push	{r4, r5, r6, lr}
34188718:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
3418871c:	6814      	ldr	r4, [r2, #0]
3418871e:	6810      	ldr	r0, [r2, #0]
34188720:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
34188722:	f020 0001 	bic.w	r0, r0, #1
34188726:	6010      	str	r0, [r2, #0]
34188728:	6890      	ldr	r0, [r2, #8]
3418872a:	f020 6060 	bic.w	r0, r0, #234881024	@ 0xe000000
3418872e:	4301      	orrs	r1, r0
34188730:	6091      	str	r1, [r2, #8]
34188732:	b31d      	cbz	r5, 3418877c <HAL_UARTEx_SetRxFifoThreshold+0x74>
34188734:	6891      	ldr	r1, [r2, #8]
34188736:	6890      	ldr	r0, [r2, #8]
34188738:	4e13      	ldr	r6, [pc, #76]	@ (34188788 <HAL_UARTEx_SetRxFifoThreshold+0x80>)
3418873a:	4d14      	ldr	r5, [pc, #80]	@ (3418878c <HAL_UARTEx_SetRxFifoThreshold+0x84>)
3418873c:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34188740:	f3c1 6c42 	ubfx	ip, r1, #25, #3
34188744:	f816 000e 	ldrb.w	r0, [r6, lr]
34188748:	f816 100c 	ldrb.w	r1, [r6, ip]
3418874c:	f815 600e 	ldrb.w	r6, [r5, lr]
34188750:	f815 500c 	ldrb.w	r5, [r5, ip]
34188754:	0100      	lsls	r0, r0, #4
34188756:	0109      	lsls	r1, r1, #4
34188758:	fbb0 f0f6 	udiv	r0, r0, r6
3418875c:	fbb1 f1f5 	udiv	r1, r1, r5
34188760:	f04f 0c00 	mov.w	ip, #0
34188764:	2520      	movs	r5, #32
34188766:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
3418876a:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
3418876e:	6014      	str	r4, [r2, #0]
34188770:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
34188774:	4660      	mov	r0, ip
34188776:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
3418877a:	bd70      	pop	{r4, r5, r6, pc}
3418877c:	2101      	movs	r1, #1
3418877e:	4608      	mov	r0, r1
34188780:	e7ee      	b.n	34188760 <HAL_UARTEx_SetRxFifoThreshold+0x58>
34188782:	2002      	movs	r0, #2
34188784:	4770      	bx	lr
34188786:	bf00      	nop
34188788:	3418c730 	.word	0x3418c730
3418878c:	3418c728 	.word	0x3418c728

34188790 <BSP_LED_Init>:
34188790:	2140      	movs	r1, #64	@ 0x40
34188792:	b5f0      	push	{r4, r5, r6, r7, lr}
34188794:	4a14      	ldr	r2, [pc, #80]	@ (341887e8 <BSP_LED_Init+0x58>)
34188796:	b089      	sub	sp, #36	@ 0x24
34188798:	f8c2 1a5c 	str.w	r1, [r2, #2652]	@ 0xa5c
3418879c:	4603      	mov	r3, r0
3418879e:	f8d2 225c 	ldr.w	r2, [r2, #604]	@ 0x25c
341887a2:	b9d0      	cbnz	r0, 341887da <BSP_LED_Init+0x4a>
341887a4:	9200      	str	r2, [sp, #0]
341887a6:	9a00      	ldr	r2, [sp, #0]
341887a8:	2701      	movs	r7, #1
341887aa:	2400      	movs	r4, #0
341887ac:	2203      	movs	r2, #3
341887ae:	480f      	ldr	r0, [pc, #60]	@ (341887ec <BSP_LED_Init+0x5c>)
341887b0:	490f      	ldr	r1, [pc, #60]	@ (341887f0 <BSP_LED_Init+0x60>)
341887b2:	f850 5023 	ldr.w	r5, [r0, r3, lsl #2]
341887b6:	f831 6013 	ldrh.w	r6, [r1, r3, lsl #1]
341887ba:	4628      	mov	r0, r5
341887bc:	a903      	add	r1, sp, #12
341887be:	e9cd 4205 	strd	r4, r2, [sp, #20]
341887c2:	e9cd 6703 	strd	r6, r7, [sp, #12]
341887c6:	f7f9 fc53 	bl	34182070 <HAL_GPIO_Init>
341887ca:	4628      	mov	r0, r5
341887cc:	463a      	mov	r2, r7
341887ce:	4631      	mov	r1, r6
341887d0:	f7f9 fe48 	bl	34182464 <HAL_GPIO_WritePin>
341887d4:	4620      	mov	r0, r4
341887d6:	b009      	add	sp, #36	@ 0x24
341887d8:	bdf0      	pop	{r4, r5, r6, r7, pc}
341887da:	2801      	cmp	r0, #1
341887dc:	bf0b      	itete	eq
341887de:	9201      	streq	r2, [sp, #4]
341887e0:	9202      	strne	r2, [sp, #8]
341887e2:	9a01      	ldreq	r2, [sp, #4]
341887e4:	9a02      	ldrne	r2, [sp, #8]
341887e6:	e7df      	b.n	341887a8 <BSP_LED_Init+0x18>
341887e8:	56028000 	.word	0x56028000
341887ec:	3418c738 	.word	0x3418c738
341887f0:	3418c744 	.word	0x3418c744

341887f4 <BSP_LED_On>:
341887f4:	b508      	push	{r3, lr}
341887f6:	4905      	ldr	r1, [pc, #20]	@ (3418880c <BSP_LED_On+0x18>)
341887f8:	4b05      	ldr	r3, [pc, #20]	@ (34188810 <BSP_LED_On+0x1c>)
341887fa:	f831 1010 	ldrh.w	r1, [r1, r0, lsl #1]
341887fe:	2200      	movs	r2, #0
34188800:	f853 0020 	ldr.w	r0, [r3, r0, lsl #2]
34188804:	f7f9 fe2e 	bl	34182464 <HAL_GPIO_WritePin>
34188808:	2000      	movs	r0, #0
3418880a:	bd08      	pop	{r3, pc}
3418880c:	3418c744 	.word	0x3418c744
34188810:	3418c738 	.word	0x3418c738

34188814 <HAL_MspInit>:
34188814:	4770      	bx	lr
34188816:	bf00      	nop

34188818 <HAL_UART_MspInit>:
34188818:	b570      	push	{r4, r5, r6, lr}
3418881a:	2100      	movs	r1, #0
3418881c:	4604      	mov	r4, r0
3418881e:	b0ec      	sub	sp, #432	@ 0x1b0
34188820:	f44f 72c8 	mov.w	r2, #400	@ 0x190
34188824:	a808      	add	r0, sp, #32
34188826:	e9cd 1102 	strd	r1, r1, [sp, #8]
3418882a:	e9cd 1104 	strd	r1, r1, [sp, #16]
3418882e:	9106      	str	r1, [sp, #24]
34188830:	f002 f876 	bl	3418a920 <memset>
34188834:	4b1c      	ldr	r3, [pc, #112]	@ (341888a8 <HAL_UART_MspInit+0x90>)
34188836:	6822      	ldr	r2, [r4, #0]
34188838:	429a      	cmp	r2, r3
3418883a:	d001      	beq.n	34188840 <HAL_UART_MspInit+0x28>
3418883c:	b06c      	add	sp, #432	@ 0x1b0
3418883e:	bd70      	pop	{r4, r5, r6, pc}
34188840:	2200      	movs	r2, #0
34188842:	f44f 7380 	mov.w	r3, #256	@ 0x100
34188846:	4919      	ldr	r1, [pc, #100]	@ (341888ac <HAL_UART_MspInit+0x94>)
34188848:	a808      	add	r0, sp, #32
3418884a:	e9cd 2308 	strd	r2, r3, [sp, #32]
3418884e:	915c      	str	r1, [sp, #368]	@ 0x170
34188850:	f7fa fea4 	bl	3418359c <HAL_RCCEx_PeriphCLKConfig>
34188854:	b9d8      	cbnz	r0, 3418888e <HAL_UART_MspInit+0x76>
34188856:	2410      	movs	r4, #16
34188858:	ed9f 6b0f 	vldr	d6, [pc, #60]	@ 34188898 <HAL_UART_MspInit+0x80>
3418885c:	ed9f 7b10 	vldr	d7, [pc, #64]	@ 341888a0 <HAL_UART_MspInit+0x88>
34188860:	2507      	movs	r5, #7
34188862:	4b13      	ldr	r3, [pc, #76]	@ (341888b0 <HAL_UART_MspInit+0x98>)
34188864:	a902      	add	r1, sp, #8
34188866:	f8c3 4a6c 	str.w	r4, [r3, #2668]	@ 0xa6c
3418886a:	f8d3 626c 	ldr.w	r6, [r3, #620]	@ 0x26c
3418886e:	4811      	ldr	r0, [pc, #68]	@ (341888b4 <HAL_UART_MspInit+0x9c>)
34188870:	9601      	str	r6, [sp, #4]
34188872:	9e01      	ldr	r6, [sp, #4]
34188874:	f8c3 4a5c 	str.w	r4, [r3, #2652]	@ 0xa5c
34188878:	f8d3 325c 	ldr.w	r3, [r3, #604]	@ 0x25c
3418887c:	ed81 7f00 	vstrw.32	q3, [r1, #0]
34188880:	9300      	str	r3, [sp, #0]
34188882:	9b00      	ldr	r3, [sp, #0]
34188884:	9506      	str	r5, [sp, #24]
34188886:	f7f9 fbf3 	bl	34182070 <HAL_GPIO_Init>
3418888a:	b06c      	add	sp, #432	@ 0x1b0
3418888c:	bd70      	pop	{r4, r5, r6, pc}
3418888e:	f7f8 fb03 	bl	34180e98 <Error_Handler>
34188892:	e7e0      	b.n	34188856 <HAL_UART_MspInit+0x3e>
34188894:	f3af 8000 	nop.w
34188898:	00000060 	.word	0x00000060
3418889c:	00000002 	.word	0x00000002
341888a0:	00000001 	.word	0x00000001
341888a4:	00000003 	.word	0x00000003
341888a8:	52001000 	.word	0x52001000
341888ac:	07000030 	.word	0x07000030
341888b0:	56028000 	.word	0x56028000
341888b4:	56021000 	.word	0x56021000

341888b8 <NMI_Handler>:
341888b8:	e7fe      	b.n	341888b8 <NMI_Handler>
341888ba:	bf00      	nop

341888bc <HardFault_Handler>:
341888bc:	e7fe      	b.n	341888bc <HardFault_Handler>
341888be:	bf00      	nop

341888c0 <MemManage_Handler>:
341888c0:	e7fe      	b.n	341888c0 <MemManage_Handler>
341888c2:	bf00      	nop

341888c4 <BusFault_Handler>:
341888c4:	e7fe      	b.n	341888c4 <BusFault_Handler>
341888c6:	bf00      	nop

341888c8 <UsageFault_Handler>:
341888c8:	e7fe      	b.n	341888c8 <UsageFault_Handler>
341888ca:	bf00      	nop

341888cc <SecureFault_Handler>:
341888cc:	e7fe      	b.n	341888cc <SecureFault_Handler>
341888ce:	bf00      	nop

341888d0 <SVC_Handler>:
341888d0:	4770      	bx	lr
341888d2:	bf00      	nop

341888d4 <DebugMon_Handler>:
341888d4:	4770      	bx	lr
341888d6:	bf00      	nop

341888d8 <PendSV_Handler>:
341888d8:	4770      	bx	lr
341888da:	bf00      	nop

341888dc <SysTick_Handler>:
341888dc:	f7f9 bb50 	b.w	34181f80 <HAL_IncTick>

341888e0 <_getpid>:
341888e0:	2001      	movs	r0, #1
341888e2:	4770      	bx	lr

341888e4 <_kill>:
341888e4:	b508      	push	{r3, lr}
341888e6:	f002 f86d 	bl	3418a9c4 <__errno>
341888ea:	2216      	movs	r2, #22
341888ec:	4603      	mov	r3, r0
341888ee:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341888f2:	601a      	str	r2, [r3, #0]
341888f4:	bd08      	pop	{r3, pc}
341888f6:	bf00      	nop

341888f8 <_exit>:
341888f8:	b508      	push	{r3, lr}
341888fa:	f002 f863 	bl	3418a9c4 <__errno>
341888fe:	2316      	movs	r3, #22
34188900:	6003      	str	r3, [r0, #0]
34188902:	e7fe      	b.n	34188902 <_exit+0xa>

34188904 <_read>:
34188904:	b570      	push	{r4, r5, r6, lr}
34188906:	1e16      	subs	r6, r2, #0
34188908:	dd07      	ble.n	3418891a <_read+0x16>
3418890a:	460c      	mov	r4, r1
3418890c:	198d      	adds	r5, r1, r6
3418890e:	f3af 8000 	nop.w
34188912:	f804 0b01 	strb.w	r0, [r4], #1
34188916:	42a5      	cmp	r5, r4
34188918:	d1f9      	bne.n	3418890e <_read+0xa>
3418891a:	4630      	mov	r0, r6
3418891c:	bd70      	pop	{r4, r5, r6, pc}
3418891e:	bf00      	nop

34188920 <_write>:
34188920:	b570      	push	{r4, r5, r6, lr}
34188922:	1e16      	subs	r6, r2, #0
34188924:	dd07      	ble.n	34188936 <_write+0x16>
34188926:	460c      	mov	r4, r1
34188928:	198d      	adds	r5, r1, r6
3418892a:	f814 0b01 	ldrb.w	r0, [r4], #1
3418892e:	f7f8 faa3 	bl	34180e78 <__io_putchar>
34188932:	42a5      	cmp	r5, r4
34188934:	d1f9      	bne.n	3418892a <_write+0xa>
34188936:	4630      	mov	r0, r6
34188938:	bd70      	pop	{r4, r5, r6, pc}
3418893a:	bf00      	nop

3418893c <_close>:
3418893c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34188940:	4770      	bx	lr
34188942:	bf00      	nop

34188944 <_fstat>:
34188944:	f44f 5300 	mov.w	r3, #8192	@ 0x2000
34188948:	2000      	movs	r0, #0
3418894a:	604b      	str	r3, [r1, #4]
3418894c:	4770      	bx	lr
3418894e:	bf00      	nop

34188950 <_isatty>:
34188950:	2001      	movs	r0, #1
34188952:	4770      	bx	lr

34188954 <_lseek>:
34188954:	2000      	movs	r0, #0
34188956:	4770      	bx	lr

34188958 <_sbrk>:
34188958:	490d      	ldr	r1, [pc, #52]	@ (34188990 <_sbrk+0x38>)
3418895a:	4603      	mov	r3, r0
3418895c:	b510      	push	{r4, lr}
3418895e:	4a0d      	ldr	r2, [pc, #52]	@ (34188994 <_sbrk+0x3c>)
34188960:	4c0d      	ldr	r4, [pc, #52]	@ (34188998 <_sbrk+0x40>)
34188962:	6808      	ldr	r0, [r1, #0]
34188964:	1b12      	subs	r2, r2, r4
34188966:	b120      	cbz	r0, 34188972 <_sbrk+0x1a>
34188968:	4403      	add	r3, r0
3418896a:	4293      	cmp	r3, r2
3418896c:	d807      	bhi.n	3418897e <_sbrk+0x26>
3418896e:	600b      	str	r3, [r1, #0]
34188970:	bd10      	pop	{r4, pc}
34188972:	4c0a      	ldr	r4, [pc, #40]	@ (3418899c <_sbrk+0x44>)
34188974:	4620      	mov	r0, r4
34188976:	4403      	add	r3, r0
34188978:	4293      	cmp	r3, r2
3418897a:	600c      	str	r4, [r1, #0]
3418897c:	d9f7      	bls.n	3418896e <_sbrk+0x16>
3418897e:	f002 f821 	bl	3418a9c4 <__errno>
34188982:	220c      	movs	r2, #12
34188984:	4603      	mov	r3, r0
34188986:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418898a:	601a      	str	r2, [r3, #0]
3418898c:	bd10      	pop	{r4, pc}
3418898e:	bf00      	nop
34188990:	341ca6f4 	.word	0x341ca6f4
34188994:	34200000 	.word	0x34200000
34188998:	00002000 	.word	0x00002000
3418899c:	341ca848 	.word	0x341ca848

341889a0 <SystemInit>:
341889a0:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
341889a4:	4b54      	ldr	r3, [pc, #336]	@ (34188af8 <SystemInit+0x158>)
341889a6:	4c55      	ldr	r4, [pc, #340]	@ (34188afc <SystemInit+0x15c>)
341889a8:	2200      	movs	r2, #0
341889aa:	609c      	str	r4, [r3, #8]
341889ac:	2001      	movs	r0, #1
341889ae:	f04f 0e04 	mov.w	lr, #4
341889b2:	2705      	movs	r7, #5
341889b4:	2606      	movs	r6, #6
341889b6:	2407      	movs	r4, #7
341889b8:	f04f 0902 	mov.w	r9, #2
341889bc:	f04f 0803 	mov.w	r8, #3
341889c0:	f240 2587 	movw	r5, #647	@ 0x287
341889c4:	494e      	ldr	r1, [pc, #312]	@ (34188b00 <SystemInit+0x160>)
341889c6:	f501 5c80 	add.w	ip, r1, #4096	@ 0x1000
341889ca:	f8c1 0a18 	str.w	r0, [r1, #2584]	@ 0xa18
341889ce:	f8cc 0218 	str.w	r0, [ip, #536]	@ 0x218
341889d2:	f8cc 0258 	str.w	r0, [ip, #600]	@ 0x258
341889d6:	f8c3 20d8 	str.w	r2, [r3, #216]	@ 0xd8
341889da:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341889de:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341889e2:	f8c3 00d8 	str.w	r0, [r3, #216]	@ 0xd8
341889e6:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341889ea:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341889ee:	f8c3 90d8 	str.w	r9, [r3, #216]	@ 0xd8
341889f2:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341889f6:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341889fa:	f8c3 80d8 	str.w	r8, [r3, #216]	@ 0xd8
341889fe:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188a02:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188a06:	f8c3 e0d8 	str.w	lr, [r3, #216]	@ 0xd8
34188a0a:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188a0e:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188a12:	f8c3 70d8 	str.w	r7, [r3, #216]	@ 0xd8
34188a16:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188a1a:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188a1e:	f8c3 60d8 	str.w	r6, [r3, #216]	@ 0xd8
34188a22:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188a26:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188a2a:	f8c3 40d8 	str.w	r4, [r3, #216]	@ 0xd8
34188a2e:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188a32:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188a36:	f8c1 0a78 	str.w	r0, [r1, #2680]	@ 0xa78
34188a3a:	4c32      	ldr	r4, [pc, #200]	@ (34188b04 <SystemInit+0x164>)
34188a3c:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188a40:	689a      	ldr	r2, [r3, #8]
34188a42:	f44f 5640 	mov.w	r6, #12288	@ 0x3000
34188a46:	6122      	str	r2, [r4, #16]
34188a48:	4a2f      	ldr	r2, [pc, #188]	@ (34188b08 <SystemInit+0x168>)
34188a4a:	2740      	movs	r7, #64	@ 0x40
34188a4c:	f8d2 e034 	ldr.w	lr, [r2, #52]	@ 0x34
34188a50:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
34188a54:	f8c2 e034 	str.w	lr, [r2, #52]	@ 0x34
34188a58:	f8d2 e038 	ldr.w	lr, [r2, #56]	@ 0x38
34188a5c:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
34188a60:	f8c2 e038 	str.w	lr, [r2, #56]	@ 0x38
34188a64:	f8d2 e03c 	ldr.w	lr, [r2, #60]	@ 0x3c
34188a68:	f44e 7e40 	orr.w	lr, lr, #768	@ 0x300
34188a6c:	f8c2 e03c 	str.w	lr, [r2, #60]	@ 0x3c
34188a70:	6565      	str	r5, [r4, #84]	@ 0x54
34188a72:	65e5      	str	r5, [r4, #92]	@ 0x5c
34188a74:	6465      	str	r5, [r4, #68]	@ 0x44
34188a76:	64e5      	str	r5, [r4, #76]	@ 0x4c
34188a78:	6665      	str	r5, [r4, #100]	@ 0x64
34188a7a:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
34188a7c:	f445 5580 	orr.w	r5, r5, #4096	@ 0x1000
34188a80:	63d5      	str	r5, [r2, #60]	@ 0x3c
34188a82:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
34188a84:	f045 0510 	orr.w	r5, r5, #16
34188a88:	63d5      	str	r5, [r2, #60]	@ 0x3c
34188a8a:	6bd2      	ldr	r2, [r2, #60]	@ 0x3c
34188a8c:	f8d1 2274 	ldr.w	r2, [r1, #628]	@ 0x274
34188a90:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34188a94:	f8c1 2274 	str.w	r2, [r1, #628]	@ 0x274
34188a98:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188a9c:	f042 0210 	orr.w	r2, r2, #16
34188aa0:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
34188aa4:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188aa8:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188aac:	f022 0210 	bic.w	r2, r2, #16
34188ab0:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
34188ab4:	f8c1 6a20 	str.w	r6, [r1, #2592]	@ 0xa20
34188ab8:	f8cc 6220 	str.w	r6, [ip, #544]	@ 0x220
34188abc:	f8c1 0a24 	str.w	r0, [r1, #2596]	@ 0xa24
34188ac0:	f8cc 0224 	str.w	r0, [ip, #548]	@ 0x224
34188ac4:	f8cc 0264 	str.w	r0, [ip, #612]	@ 0x264
34188ac8:	f8cc 725c 	str.w	r7, [ip, #604]	@ 0x25c
34188acc:	6922      	ldr	r2, [r4, #16]
34188ace:	f8cc 0278 	str.w	r0, [ip, #632]	@ 0x278
34188ad2:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
34188ad6:	f101 410a 	add.w	r1, r1, #2315255808	@ 0x8a000000
34188ada:	f442 0270 	orr.w	r2, r2, #15728640	@ 0xf00000
34188ade:	f501 41da 	add.w	r1, r1, #27904	@ 0x6d00
34188ae2:	f8c3 2088 	str.w	r2, [r3, #136]	@ 0x88
34188ae6:	f8d1 3088 	ldr.w	r3, [r1, #136]	@ 0x88
34188aea:	f443 0370 	orr.w	r3, r3, #15728640	@ 0xf00000
34188aee:	f8c1 3088 	str.w	r3, [r1, #136]	@ 0x88
34188af2:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
34188af6:	bf00      	nop
34188af8:	e000ed00 	.word	0xe000ed00
34188afc:	34180400 	.word	0x34180400
34188b00:	56028000 	.word	0x56028000
34188b04:	56008000 	.word	0x56008000
34188b08:	56024800 	.word	0x56024800

34188b0c <SystemCoreClockUpdate>:
34188b0c:	4a71      	ldr	r2, [pc, #452]	@ (34188cd4 <SystemCoreClockUpdate+0x1c8>)
34188b0e:	6a13      	ldr	r3, [r2, #32]
34188b10:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34188b14:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34188b18:	d03a      	beq.n	34188b90 <SystemCoreClockUpdate+0x84>
34188b1a:	d808      	bhi.n	34188b2e <SystemCoreClockUpdate+0x22>
34188b1c:	2b00      	cmp	r3, #0
34188b1e:	d03b      	beq.n	34188b98 <SystemCoreClockUpdate+0x8c>
34188b20:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34188b22:	0598      	lsls	r0, r3, #22
34188b24:	d444      	bmi.n	34188bb0 <SystemCoreClockUpdate+0xa4>
34188b26:	4b6c      	ldr	r3, [pc, #432]	@ (34188cd8 <SystemCoreClockUpdate+0x1cc>)
34188b28:	4a6c      	ldr	r2, [pc, #432]	@ (34188cdc <SystemCoreClockUpdate+0x1d0>)
34188b2a:	6013      	str	r3, [r2, #0]
34188b2c:	4770      	bx	lr
34188b2e:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34188b32:	d139      	bne.n	34188ba8 <SystemCoreClockUpdate+0x9c>
34188b34:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34188b38:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34188b3c:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34188b40:	d03a      	beq.n	34188bb8 <SystemCoreClockUpdate+0xac>
34188b42:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34188b46:	f000 8089 	beq.w	34188c5c <SystemCoreClockUpdate+0x150>
34188b4a:	2b00      	cmp	r3, #0
34188b4c:	d17b      	bne.n	34188c46 <SystemCoreClockUpdate+0x13a>
34188b4e:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34188b52:	0119      	lsls	r1, r3, #4
34188b54:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188b58:	f140 808c 	bpl.w	34188c74 <SystemCoreClockUpdate+0x168>
34188b5c:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188b60:	f000 809f 	beq.w	34188ca2 <SystemCoreClockUpdate+0x196>
34188b64:	f200 8092 	bhi.w	34188c8c <SystemCoreClockUpdate+0x180>
34188b68:	2800      	cmp	r0, #0
34188b6a:	f000 8088 	beq.w	34188c7e <SystemCoreClockUpdate+0x172>
34188b6e:	4b59      	ldr	r3, [pc, #356]	@ (34188cd4 <SystemCoreClockUpdate+0x1c8>)
34188b70:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188b72:	059b      	lsls	r3, r3, #22
34188b74:	f100 80a3 	bmi.w	34188cbe <SystemCoreClockUpdate+0x1b2>
34188b78:	4b57      	ldr	r3, [pc, #348]	@ (34188cd8 <SystemCoreClockUpdate+0x1cc>)
34188b7a:	4a56      	ldr	r2, [pc, #344]	@ (34188cd4 <SystemCoreClockUpdate+0x1c8>)
34188b7c:	f8d2 20c4 	ldr.w	r2, [r2, #196]	@ 0xc4
34188b80:	f3c2 4207 	ubfx	r2, r2, #16, #8
34188b84:	3201      	adds	r2, #1
34188b86:	fbb3 f3f2 	udiv	r3, r3, r2
34188b8a:	4a54      	ldr	r2, [pc, #336]	@ (34188cdc <SystemCoreClockUpdate+0x1d0>)
34188b8c:	6013      	str	r3, [r2, #0]
34188b8e:	4770      	bx	lr
34188b90:	4b53      	ldr	r3, [pc, #332]	@ (34188ce0 <SystemCoreClockUpdate+0x1d4>)
34188b92:	4a52      	ldr	r2, [pc, #328]	@ (34188cdc <SystemCoreClockUpdate+0x1d0>)
34188b94:	6013      	str	r3, [r2, #0]
34188b96:	4770      	bx	lr
34188b98:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188b9a:	4b52      	ldr	r3, [pc, #328]	@ (34188ce4 <SystemCoreClockUpdate+0x1d8>)
34188b9c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188ba0:	40d3      	lsrs	r3, r2
34188ba2:	4a4e      	ldr	r2, [pc, #312]	@ (34188cdc <SystemCoreClockUpdate+0x1d0>)
34188ba4:	6013      	str	r3, [r2, #0]
34188ba6:	4770      	bx	lr
34188ba8:	2300      	movs	r3, #0
34188baa:	4a4c      	ldr	r2, [pc, #304]	@ (34188cdc <SystemCoreClockUpdate+0x1d0>)
34188bac:	6013      	str	r3, [r2, #0]
34188bae:	4770      	bx	lr
34188bb0:	4b4d      	ldr	r3, [pc, #308]	@ (34188ce8 <SystemCoreClockUpdate+0x1dc>)
34188bb2:	4a4a      	ldr	r2, [pc, #296]	@ (34188cdc <SystemCoreClockUpdate+0x1d0>)
34188bb4:	6013      	str	r3, [r2, #0]
34188bb6:	4770      	bx	lr
34188bb8:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34188bbc:	0119      	lsls	r1, r3, #4
34188bbe:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188bc2:	d4cb      	bmi.n	34188b5c <SystemCoreClockUpdate+0x50>
34188bc4:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188bc8:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188bcc:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188bd0:	f3c3 230b 	ubfx	r3, r3, #8, #12
34188bd4:	ee07 3a90 	vmov	s15, r3
34188bd8:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
34188bdc:	ee06 3a90 	vmov	s13, r3
34188be0:	f3c2 63c2 	ubfx	r3, r2, #27, #3
34188be4:	ee06 3a10 	vmov	s12, r3
34188be8:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188bec:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188bf0:	ee05 ca90 	vmov	s11, ip
34188bf4:	ee07 3a10 	vmov	s14, r3
34188bf8:	d05e      	beq.n	34188cb8 <SystemCoreClockUpdate+0x1ac>
34188bfa:	d84c      	bhi.n	34188c96 <SystemCoreClockUpdate+0x18a>
34188bfc:	2800      	cmp	r0, #0
34188bfe:	d052      	beq.n	34188ca6 <SystemCoreClockUpdate+0x19a>
34188c00:	4b34      	ldr	r3, [pc, #208]	@ (34188cd4 <SystemCoreClockUpdate+0x1c8>)
34188c02:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188c04:	059a      	lsls	r2, r3, #22
34188c06:	d561      	bpl.n	34188ccc <SystemCoreClockUpdate+0x1c0>
34188c08:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188ce8 <SystemCoreClockUpdate+0x1dc>
34188c0c:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188c10:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34188c14:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34188c18:	eddf 4a34 	vldr	s9, [pc, #208]	@ 34188cec <SystemCoreClockUpdate+0x1e0>
34188c1c:	eee6 7aa4 	vfma.f32	s15, s13, s9
34188c20:	eef8 5ae5 	vcvt.f32.s32	s11, s11
34188c24:	ee67 7a85 	vmul.f32	s15, s15, s10
34188c28:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34188c2c:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34188c30:	eec7 6aa5 	vdiv.f32	s13, s15, s11
34188c34:	ee26 7a07 	vmul.f32	s14, s12, s14
34188c38:	eec6 7a87 	vdiv.f32	s15, s13, s14
34188c3c:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34188c40:	ee17 3a90 	vmov	r3, s15
34188c44:	e799      	b.n	34188b7a <SystemCoreClockUpdate+0x6e>
34188c46:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34188c4a:	0119      	lsls	r1, r3, #4
34188c4c:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188c50:	d484      	bmi.n	34188b5c <SystemCoreClockUpdate+0x50>
34188c52:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
34188c56:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
34188c5a:	e7b7      	b.n	34188bcc <SystemCoreClockUpdate+0xc0>
34188c5c:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34188c60:	0119      	lsls	r1, r3, #4
34188c62:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188c66:	f53f af79 	bmi.w	34188b5c <SystemCoreClockUpdate+0x50>
34188c6a:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
34188c6e:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
34188c72:	e7ab      	b.n	34188bcc <SystemCoreClockUpdate+0xc0>
34188c74:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188c78:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
34188c7c:	e7a6      	b.n	34188bcc <SystemCoreClockUpdate+0xc0>
34188c7e:	4a15      	ldr	r2, [pc, #84]	@ (34188cd4 <SystemCoreClockUpdate+0x1c8>)
34188c80:	4b18      	ldr	r3, [pc, #96]	@ (34188ce4 <SystemCoreClockUpdate+0x1d8>)
34188c82:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188c84:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188c88:	40d3      	lsrs	r3, r2
34188c8a:	e776      	b.n	34188b7a <SystemCoreClockUpdate+0x6e>
34188c8c:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188c90:	d11a      	bne.n	34188cc8 <SystemCoreClockUpdate+0x1bc>
34188c92:	4b17      	ldr	r3, [pc, #92]	@ (34188cf0 <SystemCoreClockUpdate+0x1e4>)
34188c94:	e771      	b.n	34188b7a <SystemCoreClockUpdate+0x6e>
34188c96:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188c9a:	d112      	bne.n	34188cc2 <SystemCoreClockUpdate+0x1b6>
34188c9c:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188cf0 <SystemCoreClockUpdate+0x1e4>
34188ca0:	e7b4      	b.n	34188c0c <SystemCoreClockUpdate+0x100>
34188ca2:	4b0f      	ldr	r3, [pc, #60]	@ (34188ce0 <SystemCoreClockUpdate+0x1d4>)
34188ca4:	e769      	b.n	34188b7a <SystemCoreClockUpdate+0x6e>
34188ca6:	4a0b      	ldr	r2, [pc, #44]	@ (34188cd4 <SystemCoreClockUpdate+0x1c8>)
34188ca8:	4b0e      	ldr	r3, [pc, #56]	@ (34188ce4 <SystemCoreClockUpdate+0x1d8>)
34188caa:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188cac:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188cb0:	40d3      	lsrs	r3, r2
34188cb2:	ee05 3a10 	vmov	s10, r3
34188cb6:	e7a9      	b.n	34188c0c <SystemCoreClockUpdate+0x100>
34188cb8:	ed9f 5a09 	vldr	s10, [pc, #36]	@ 34188ce0 <SystemCoreClockUpdate+0x1d4>
34188cbc:	e7a6      	b.n	34188c0c <SystemCoreClockUpdate+0x100>
34188cbe:	4b0a      	ldr	r3, [pc, #40]	@ (34188ce8 <SystemCoreClockUpdate+0x1dc>)
34188cc0:	e75b      	b.n	34188b7a <SystemCoreClockUpdate+0x6e>
34188cc2:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 34188cf4 <SystemCoreClockUpdate+0x1e8>
34188cc6:	e7a3      	b.n	34188c10 <SystemCoreClockUpdate+0x104>
34188cc8:	2300      	movs	r3, #0
34188cca:	e756      	b.n	34188b7a <SystemCoreClockUpdate+0x6e>
34188ccc:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188cd8 <SystemCoreClockUpdate+0x1cc>
34188cd0:	e79c      	b.n	34188c0c <SystemCoreClockUpdate+0x100>
34188cd2:	bf00      	nop
34188cd4:	56028000 	.word	0x56028000
34188cd8:	003d0900 	.word	0x003d0900
34188cdc:	341c3810 	.word	0x341c3810
34188ce0:	02dc6c00 	.word	0x02dc6c00
34188ce4:	03d09000 	.word	0x03d09000
34188ce8:	00f42400 	.word	0x00f42400
34188cec:	33800000 	.word	0x33800000
34188cf0:	00bb8000 	.word	0x00bb8000
34188cf4:	00000000 	.word	0x00000000

34188cf8 <__acle_se_SECURE_SystemCoreClockUpdate>:
34188cf8:	ed6d cf81 	vstr	FPCXTNS, [sp, #-4]!
34188cfc:	4a6f      	ldr	r2, [pc, #444]	@ (34188ebc <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188cfe:	6a13      	ldr	r3, [r2, #32]
34188d00:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34188d04:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34188d08:	d036      	beq.n	34188d78 <__acle_se_SECURE_SystemCoreClockUpdate+0x80>
34188d0a:	d806      	bhi.n	34188d1a <__acle_se_SECURE_SystemCoreClockUpdate+0x22>
34188d0c:	2b00      	cmp	r3, #0
34188d0e:	d03d      	beq.n	34188d8c <__acle_se_SECURE_SystemCoreClockUpdate+0x94>
34188d10:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34188d12:	0598      	lsls	r0, r3, #22
34188d14:	d442      	bmi.n	34188d9c <__acle_se_SECURE_SystemCoreClockUpdate+0xa4>
34188d16:	486a      	ldr	r0, [pc, #424]	@ (34188ec0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
34188d18:	e02f      	b.n	34188d7a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188d1a:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34188d1e:	d13b      	bne.n	34188d98 <__acle_se_SECURE_SystemCoreClockUpdate+0xa0>
34188d20:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34188d24:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34188d28:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34188d2c:	d038      	beq.n	34188da0 <__acle_se_SECURE_SystemCoreClockUpdate+0xa8>
34188d2e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34188d32:	f000 8087 	beq.w	34188e44 <__acle_se_SECURE_SystemCoreClockUpdate+0x14c>
34188d36:	2b00      	cmp	r3, #0
34188d38:	d179      	bne.n	34188e2e <__acle_se_SECURE_SystemCoreClockUpdate+0x136>
34188d3a:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34188d3e:	0119      	lsls	r1, r3, #4
34188d40:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188d44:	f140 808a 	bpl.w	34188e5c <__acle_se_SECURE_SystemCoreClockUpdate+0x164>
34188d48:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188d4c:	f000 809d 	beq.w	34188e8a <__acle_se_SECURE_SystemCoreClockUpdate+0x192>
34188d50:	f200 8090 	bhi.w	34188e74 <__acle_se_SECURE_SystemCoreClockUpdate+0x17c>
34188d54:	2800      	cmp	r0, #0
34188d56:	f000 8086 	beq.w	34188e66 <__acle_se_SECURE_SystemCoreClockUpdate+0x16e>
34188d5a:	4b58      	ldr	r3, [pc, #352]	@ (34188ebc <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188d5c:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188d5e:	059b      	lsls	r3, r3, #22
34188d60:	f100 80a1 	bmi.w	34188ea6 <__acle_se_SECURE_SystemCoreClockUpdate+0x1ae>
34188d64:	4856      	ldr	r0, [pc, #344]	@ (34188ec0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
34188d66:	4b55      	ldr	r3, [pc, #340]	@ (34188ebc <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188d68:	f8d3 30c4 	ldr.w	r3, [r3, #196]	@ 0xc4
34188d6c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34188d70:	3301      	adds	r3, #1
34188d72:	fbb0 f0f3 	udiv	r0, r0, r3
34188d76:	e000      	b.n	34188d7a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188d78:	4852      	ldr	r0, [pc, #328]	@ (34188ec4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188d7a:	4b53      	ldr	r3, [pc, #332]	@ (34188ec8 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d0>)
34188d7c:	6018      	str	r0, [r3, #0]
34188d7e:	ec9f 0a10 	vscclrm	{s0-s15, VPR}
34188d82:	e89f 900e 	clrm	{r1, r2, r3, ip, APSR}
34188d86:	ecfd cf81 	vldr	FPCXTNS, [sp], #4
34188d8a:	4774      	bxns	lr
34188d8c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34188d8e:	484f      	ldr	r0, [pc, #316]	@ (34188ecc <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188d90:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188d94:	40d8      	lsrs	r0, r3
34188d96:	e7f0      	b.n	34188d7a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188d98:	2000      	movs	r0, #0
34188d9a:	e7ee      	b.n	34188d7a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188d9c:	484c      	ldr	r0, [pc, #304]	@ (34188ed0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188d9e:	e7ec      	b.n	34188d7a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188da0:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34188da4:	0119      	lsls	r1, r3, #4
34188da6:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188daa:	d4cd      	bmi.n	34188d48 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188dac:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188db0:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188db4:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188db8:	f3c3 230b 	ubfx	r3, r3, #8, #12
34188dbc:	ee07 3a90 	vmov	s15, r3
34188dc0:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
34188dc4:	ee06 3a90 	vmov	s13, r3
34188dc8:	f3c2 63c2 	ubfx	r3, r2, #27, #3
34188dcc:	ee06 3a10 	vmov	s12, r3
34188dd0:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188dd4:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188dd8:	ee05 ca90 	vmov	s11, ip
34188ddc:	ee07 3a10 	vmov	s14, r3
34188de0:	d05e      	beq.n	34188ea0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1a8>
34188de2:	d84c      	bhi.n	34188e7e <__acle_se_SECURE_SystemCoreClockUpdate+0x186>
34188de4:	2800      	cmp	r0, #0
34188de6:	d052      	beq.n	34188e8e <__acle_se_SECURE_SystemCoreClockUpdate+0x196>
34188de8:	4b34      	ldr	r3, [pc, #208]	@ (34188ebc <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188dea:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188dec:	059a      	lsls	r2, r3, #22
34188dee:	d561      	bpl.n	34188eb4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1bc>
34188df0:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188ed0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>
34188df4:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188df8:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34188dfc:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34188e00:	eddf 4a34 	vldr	s9, [pc, #208]	@ 34188ed4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1dc>
34188e04:	eee6 7aa4 	vfma.f32	s15, s13, s9
34188e08:	eef8 5ae5 	vcvt.f32.s32	s11, s11
34188e0c:	ee67 7a85 	vmul.f32	s15, s15, s10
34188e10:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34188e14:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34188e18:	eec7 6aa5 	vdiv.f32	s13, s15, s11
34188e1c:	ee26 7a07 	vmul.f32	s14, s12, s14
34188e20:	eec6 7a87 	vdiv.f32	s15, s13, s14
34188e24:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34188e28:	ee17 0a90 	vmov	r0, s15
34188e2c:	e79b      	b.n	34188d66 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188e2e:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34188e32:	0119      	lsls	r1, r3, #4
34188e34:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188e38:	d486      	bmi.n	34188d48 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188e3a:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
34188e3e:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
34188e42:	e7b7      	b.n	34188db4 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188e44:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34188e48:	0119      	lsls	r1, r3, #4
34188e4a:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188e4e:	f53f af7b 	bmi.w	34188d48 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188e52:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
34188e56:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
34188e5a:	e7ab      	b.n	34188db4 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188e5c:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188e60:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
34188e64:	e7a6      	b.n	34188db4 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188e66:	4b15      	ldr	r3, [pc, #84]	@ (34188ebc <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188e68:	4818      	ldr	r0, [pc, #96]	@ (34188ecc <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188e6a:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34188e6c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188e70:	40d8      	lsrs	r0, r3
34188e72:	e778      	b.n	34188d66 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188e74:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188e78:	d11a      	bne.n	34188eb0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b8>
34188e7a:	4817      	ldr	r0, [pc, #92]	@ (34188ed8 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>)
34188e7c:	e773      	b.n	34188d66 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188e7e:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188e82:	d112      	bne.n	34188eaa <__acle_se_SECURE_SystemCoreClockUpdate+0x1b2>
34188e84:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188ed8 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>
34188e88:	e7b4      	b.n	34188df4 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188e8a:	480e      	ldr	r0, [pc, #56]	@ (34188ec4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188e8c:	e76b      	b.n	34188d66 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188e8e:	4a0b      	ldr	r2, [pc, #44]	@ (34188ebc <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188e90:	4b0e      	ldr	r3, [pc, #56]	@ (34188ecc <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188e92:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188e94:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188e98:	40d3      	lsrs	r3, r2
34188e9a:	ee05 3a10 	vmov	s10, r3
34188e9e:	e7a9      	b.n	34188df4 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188ea0:	ed9f 5a08 	vldr	s10, [pc, #32]	@ 34188ec4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>
34188ea4:	e7a6      	b.n	34188df4 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188ea6:	480a      	ldr	r0, [pc, #40]	@ (34188ed0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188ea8:	e75d      	b.n	34188d66 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188eaa:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 34188edc <__acle_se_SECURE_SystemCoreClockUpdate+0x1e4>
34188eae:	e7a3      	b.n	34188df8 <__acle_se_SECURE_SystemCoreClockUpdate+0x100>
34188eb0:	2000      	movs	r0, #0
34188eb2:	e758      	b.n	34188d66 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188eb4:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188ec0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>
34188eb8:	e79c      	b.n	34188df4 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188eba:	bf00      	nop
34188ebc:	56028000 	.word	0x56028000
34188ec0:	003d0900 	.word	0x003d0900
34188ec4:	02dc6c00 	.word	0x02dc6c00
34188ec8:	341c3810 	.word	0x341c3810
34188ecc:	03d09000 	.word	0x03d09000
34188ed0:	00f42400 	.word	0x00f42400
34188ed4:	33800000 	.word	0x33800000
34188ed8:	00bb8000 	.word	0x00bb8000
34188edc:	00000000 	.word	0x00000000

34188ee0 <Reset_Handler>:
34188ee0:	480f      	ldr	r0, [pc, #60]	@ (34188f20 <LoopForever+0x4>)
34188ee2:	f380 880a 	msr	MSPLIM, r0
34188ee6:	480f      	ldr	r0, [pc, #60]	@ (34188f24 <LoopForever+0x8>)
34188ee8:	4685      	mov	sp, r0
34188eea:	f7ff fd59 	bl	341889a0 <SystemInit>
34188eee:	480e      	ldr	r0, [pc, #56]	@ (34188f28 <LoopForever+0xc>)
34188ef0:	490e      	ldr	r1, [pc, #56]	@ (34188f2c <LoopForever+0x10>)
34188ef2:	4a0f      	ldr	r2, [pc, #60]	@ (34188f30 <LoopForever+0x14>)
34188ef4:	2300      	movs	r3, #0
34188ef6:	e002      	b.n	34188efe <LoopCopyDataInit>

34188ef8 <CopyDataInit>:
34188ef8:	58d4      	ldr	r4, [r2, r3]
34188efa:	50c4      	str	r4, [r0, r3]
34188efc:	3304      	adds	r3, #4

34188efe <LoopCopyDataInit>:
34188efe:	18c4      	adds	r4, r0, r3
34188f00:	428c      	cmp	r4, r1
34188f02:	d3f9      	bcc.n	34188ef8 <CopyDataInit>
34188f04:	4a0b      	ldr	r2, [pc, #44]	@ (34188f34 <LoopForever+0x18>)
34188f06:	4c0c      	ldr	r4, [pc, #48]	@ (34188f38 <LoopForever+0x1c>)
34188f08:	2300      	movs	r3, #0
34188f0a:	e001      	b.n	34188f10 <LoopFillZerobss>

34188f0c <FillZerobss>:
34188f0c:	6013      	str	r3, [r2, #0]
34188f0e:	3204      	adds	r2, #4

34188f10 <LoopFillZerobss>:
34188f10:	42a2      	cmp	r2, r4
34188f12:	d3fb      	bcc.n	34188f0c <FillZerobss>
34188f14:	f001 fd5c 	bl	3418a9d0 <__libc_init_array>
34188f18:	f7f8 f85e 	bl	34180fd8 <main>

34188f1c <LoopForever>:
34188f1c:	e7fe      	b.n	34188f1c <LoopForever>
34188f1e:	0000      	.short	0x0000
34188f20:	341fe000 	.word	0x341fe000
34188f24:	34200000 	.word	0x34200000
34188f28:	341c0000 	.word	0x341c0000
34188f2c:	341c39dc 	.word	0x341c39dc
34188f30:	3418f304 	.word	0x3418f304
34188f34:	341c39e0 	.word	0x341c39e0
34188f38:	341ca844 	.word	0x341ca844

34188f3c <ADC1_2_IRQHandler>:
34188f3c:	e7fe      	b.n	34188f3c <ADC1_2_IRQHandler>
	...

34188f40 <_arm_radix4_butterfly_inverse_f16_mve>:
34188f40:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34188f44:	ed2d 8b10 	vpush	{d8-d15}
34188f48:	2400      	movs	r4, #0
34188f4a:	b091      	sub	sp, #68	@ 0x44
34188f4c:	4616      	mov	r6, r2
34188f4e:	ea4f 0a92 	mov.w	sl, r2, lsr #2
34188f52:	4690      	mov	r8, r2
34188f54:	4603      	mov	r3, r0
34188f56:	f04f 0b01 	mov.w	fp, #1
34188f5a:	4652      	mov	r2, sl
34188f5c:	4655      	mov	r5, sl
34188f5e:	ed8d 091f 	vstr.16	s0, [sp, #62]	@ 0x3e
34188f62:	4620      	mov	r0, r4
34188f64:	910d      	str	r1, [sp, #52]	@ 0x34
34188f66:	960e      	str	r6, [sp, #56]	@ 0x38
34188f68:	e9d3 1404 	ldrd	r1, r4, [r3, #16]
34188f6c:	69de      	ldr	r6, [r3, #28]
34188f6e:	580f      	ldr	r7, [r1, r0]
34188f70:	5821      	ldr	r1, [r4, r0]
34188f72:	eb06 0e47 	add.w	lr, r6, r7, lsl #1
34188f76:	6a1f      	ldr	r7, [r3, #32]
34188f78:	699c      	ldr	r4, [r3, #24]
34188f7a:	eb07 0141 	add.w	r1, r7, r1, lsl #1
34188f7e:	5824      	ldr	r4, [r4, r0]
34188f80:	9106      	str	r1, [sp, #24]
34188f82:	6a59      	ldr	r1, [r3, #36]	@ 0x24
34188f84:	f1bb 0f00 	cmp.w	fp, #0
34188f88:	eb01 0144 	add.w	r1, r1, r4, lsl #1
34188f8c:	9107      	str	r1, [sp, #28]
34188f8e:	4611      	mov	r1, r2
34188f90:	ea4f 0292 	mov.w	r2, r2, lsr #2
34188f94:	dd62      	ble.n	3418905c <_arm_radix4_butterfly_inverse_f16_mve+0x11c>
34188f96:	ea4f 0488 	mov.w	r4, r8, lsl #2
34188f9a:	f04f 0800 	mov.w	r8, #0
34188f9e:	e9cd e508 	strd	lr, r5, [sp, #32]
34188fa2:	e9cd 010a 	strd	r0, r1, [sp, #40]	@ 0x28
34188fa6:	9400      	str	r4, [sp, #0]
34188fa8:	eb01 0941 	add.w	r9, r1, r1, lsl #1
34188fac:	00cc      	lsls	r4, r1, #3
34188fae:	f8dd c034 	ldr.w	ip, [sp, #52]	@ 0x34
34188fb2:	ea4f 0989 	mov.w	r9, r9, lsl #2
34188fb6:	ea4f 0a81 	mov.w	sl, r1, lsl #2
34188fba:	9405      	str	r4, [sp, #20]
34188fbc:	930c      	str	r3, [sp, #48]	@ 0x30
34188fbe:	9b05      	ldr	r3, [sp, #20]
34188fc0:	ed9c 7e80 	vldrh.u16	q3, [ip, #0]
34188fc4:	4463      	add	r3, ip
34188fc6:	ed93 5e80 	vldrh.u16	q2, [r3, #0]
34188fca:	eb0a 010c 	add.w	r1, sl, ip
34188fce:	eb0c 0009 	add.w	r0, ip, r9
34188fd2:	b3ca      	cbz	r2, 34189048 <_arm_radix4_butterfly_inverse_f16_mve+0x108>
34188fd4:	e9dd 6706 	ldrd	r6, r7, [sp, #24]
34188fd8:	4664      	mov	r4, ip
34188fda:	f042 e001 	dls	lr, r2
34188fde:	9d08      	ldr	r5, [sp, #32]
34188fe0:	ed90 9e80 	vldrh.u16	q4, [r0, #0]
34188fe4:	ed91 3e80 	vldrh.u16	q1, [r1, #0]
34188fe8:	ef16 0d44 	vadd.f16	q0, q3, q2
34188fec:	ef36 6d44 	vsub.f16	q3, q3, q2
34188ff0:	ef18 4d42 	vadd.f16	q2, q4, q1
34188ff4:	ef32 2d48 	vsub.f16	q1, q1, q4
34188ff8:	ef10 8d44 	vadd.f16	q4, q0, q2
34188ffc:	ed84 9e80 	vstrh.16	q4, [r4, #0]
34189000:	ef30 4d44 	vsub.f16	q2, q0, q2
34189004:	ecb6 9e88 	vldrh.u16	q4, [r6], #16
34189008:	fc86 0842 	vcadd.f16	q0, q3, q1, #90
3418900c:	fd86 6842 	vcadd.f16	q3, q3, q1, #270
34189010:	ee38 2e04 	vcmul.f16	q1, q4, q2, #0
34189014:	fca8 2844 	vcmla.f16	q1, q4, q2, #90
34189018:	eca1 3e88 	vstrh.16	q1, [r1], #16
3418901c:	ecb5 3e88 	vldrh.u16	q1, [r5], #16
34189020:	ee32 4e00 	vcmul.f16	q2, q1, q0, #0
34189024:	fca2 4840 	vcmla.f16	q2, q1, q0, #90
34189028:	ed83 5e80 	vstrh.16	q2, [r3, #0]
3418902c:	ecb7 3e88 	vldrh.u16	q1, [r7], #16
34189030:	ee32 4e06 	vcmul.f16	q2, q1, q3, #0
34189034:	fca2 4846 	vcmla.f16	q2, q1, q3, #90
34189038:	eca0 5e88 	vstrh.16	q2, [r0], #16
3418903c:	edb4 7e88 	vldrh.u16	q3, [r4, #16]!
34189040:	edb3 5e88 	vldrh.u16	q2, [r3, #16]!
34189044:	f00f c035 	le	lr, 34188fe0 <_arm_radix4_butterfly_inverse_f16_mve+0xa0>
34189048:	9b00      	ldr	r3, [sp, #0]
3418904a:	f108 0801 	add.w	r8, r8, #1
3418904e:	45d8      	cmp	r8, fp
34189050:	449c      	add	ip, r3
34189052:	d1b4      	bne.n	34188fbe <_arm_radix4_butterfly_inverse_f16_mve+0x7e>
34189054:	e9dd 5009 	ldrd	r5, r0, [sp, #36]	@ 0x24
34189058:	e9dd 130b 	ldrd	r1, r3, [sp, #44]	@ 0x2c
3418905c:	10ad      	asrs	r5, r5, #2
3418905e:	2d01      	cmp	r5, #1
34189060:	4688      	mov	r8, r1
34189062:	ea4f 0b8b 	mov.w	fp, fp, lsl #2
34189066:	f100 0004 	add.w	r0, r0, #4
3418906a:	f73f af7d 	bgt.w	34188f68 <_arm_radix4_butterfly_inverse_f16_mve+0x28>
3418906e:	e9dd 560d 	ldrd	r5, r6, [sp, #52]	@ 0x34
34189072:	4b26      	ldr	r3, [pc, #152]	@ (3418910c <_arm_radix4_butterfly_inverse_f16_mve+0x1cc>)
34189074:	eea4 5b10 	vdup.32	q2, r5
34189078:	ed93 7f00 	vldrw.u32	q3, [r3, #0]
3418907c:	ef24 4846 	vadd.i32	q2, q2, q3
34189080:	ef24 6154 	vmov	q3, q2
34189084:	fdb6 3e10 	vldrw.u32	q1, [q3, #64]!
34189088:	f8bd 003e 	ldrh.w	r0, [sp, #62]	@ 0x3e
3418908c:	0936      	lsrs	r6, r6, #4
3418908e:	f046 e001 	dls	lr, r6
34189092:	fdb4 9e10 	vldrw.u32	q4, [q2, #64]!
34189096:	fd96 de02 	vldrw.u32	q6, [q3, #8]
3418909a:	eeaa 0b30 	vdup.16	q5, r0
3418909e:	fd96 fe03 	vldrw.u32	q7, [q3, #12]
341890a2:	ef38 4d4c 	vsub.f16	q2, q4, q6
341890a6:	fd96 3e01 	vldrw.u32	q1, [q3, #4]
341890aa:	ed8d 5e80 	vstrh.16	q2, [sp, #0]
341890ae:	ef18 0d4c 	vadd.f16	q0, q4, q6
341890b2:	ef1e 4d42 	vadd.f16	q2, q7, q1
341890b6:	ef26 c156 	vmov	q6, q3
341890ba:	ef32 2d4e 	vsub.f16	q1, q1, q7
341890be:	ef10 ed44 	vadd.f16	q7, q0, q2
341890c2:	ef30 4d44 	vsub.f16	q2, q0, q2
341890c6:	fdbc 9e10 	vldrw.u32	q4, [q6, #64]!
341890ca:	ff14 4d5a 	vmul.f16	q2, q2, q5
341890ce:	fdb6 de10 	vldrw.u32	q6, [q3, #64]!
341890d2:	ff1e ed5a 	vmul.f16	q7, q7, q5
341890d6:	fd06 fe10 	vstrw.32	q7, [q3, #-64]
341890da:	fd06 5e0f 	vstrw.32	q2, [q3, #-60]
341890de:	ed9d 5e80 	vldrh.u16	q2, [sp, #0]
341890e2:	fc84 0842 	vcadd.f16	q0, q2, q1, #90
341890e6:	fd84 4842 	vcadd.f16	q2, q2, q1, #270
341890ea:	ff10 0d5a 	vmul.f16	q0, q0, q5
341890ee:	ff14 4d5a 	vmul.f16	q2, q2, q5
341890f2:	fd06 1e0e 	vstrw.32	q0, [q3, #-56]
341890f6:	fd96 de02 	vldrw.u32	q6, [q3, #8]
341890fa:	fd06 5e0d 	vstrw.32	q2, [q3, #-52]
341890fe:	f00f c033 	le	lr, 3418909e <_arm_radix4_butterfly_inverse_f16_mve+0x15e>
34189102:	b011      	add	sp, #68	@ 0x44
34189104:	ecbd 8b10 	vpop	{d8-d15}
34189108:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418910c:	3418c760 	.word	0x3418c760

34189110 <_arm_radix4_butterfly_f16_mve>:
34189110:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189114:	4616      	mov	r6, r2
34189116:	2400      	movs	r4, #0
34189118:	4602      	mov	r2, r0
3418911a:	ed2d 8b10 	vpush	{d8-d15}
3418911e:	ea4f 0a96 	mov.w	sl, r6, lsr #2
34189122:	4613      	mov	r3, r2
34189124:	f04f 0b01 	mov.w	fp, #1
34189128:	4655      	mov	r5, sl
3418912a:	46b0      	mov	r8, r6
3418912c:	4620      	mov	r0, r4
3418912e:	4652      	mov	r2, sl
34189130:	b08d      	sub	sp, #52	@ 0x34
34189132:	e9cd 160a 	strd	r1, r6, [sp, #40]	@ 0x28
34189136:	e9d3 1404 	ldrd	r1, r4, [r3, #16]
3418913a:	699e      	ldr	r6, [r3, #24]
3418913c:	5809      	ldr	r1, [r1, r0]
3418913e:	5837      	ldr	r7, [r6, r0]
34189140:	69de      	ldr	r6, [r3, #28]
34189142:	5824      	ldr	r4, [r4, r0]
34189144:	eb06 0e41 	add.w	lr, r6, r1, lsl #1
34189148:	6a19      	ldr	r1, [r3, #32]
3418914a:	f1bb 0f00 	cmp.w	fp, #0
3418914e:	eb01 0144 	add.w	r1, r1, r4, lsl #1
34189152:	6a5c      	ldr	r4, [r3, #36]	@ 0x24
34189154:	9103      	str	r1, [sp, #12]
34189156:	eb04 0447 	add.w	r4, r4, r7, lsl #1
3418915a:	4611      	mov	r1, r2
3418915c:	9404      	str	r4, [sp, #16]
3418915e:	ea4f 0292 	mov.w	r2, r2, lsr #2
34189162:	dd60      	ble.n	34189226 <_arm_radix4_butterfly_f16_mve+0x116>
34189164:	ea4f 0988 	mov.w	r9, r8, lsl #2
34189168:	f04f 0800 	mov.w	r8, #0
3418916c:	eb01 0441 	add.w	r4, r1, r1, lsl #1
34189170:	00a4      	lsls	r4, r4, #2
34189172:	e9cd e505 	strd	lr, r5, [sp, #20]
34189176:	e9cd 0107 	strd	r0, r1, [sp, #28]
3418917a:	9402      	str	r4, [sp, #8]
3418917c:	f8dd c028 	ldr.w	ip, [sp, #40]	@ 0x28
34189180:	00cc      	lsls	r4, r1, #3
34189182:	ea4f 0a81 	mov.w	sl, r1, lsl #2
34189186:	9401      	str	r4, [sp, #4]
34189188:	9309      	str	r3, [sp, #36]	@ 0x24
3418918a:	9b01      	ldr	r3, [sp, #4]
3418918c:	9802      	ldr	r0, [sp, #8]
3418918e:	4463      	add	r3, ip
34189190:	ed9c 7e80 	vldrh.u16	q3, [ip, #0]
34189194:	ed93 5e80 	vldrh.u16	q2, [r3, #0]
34189198:	eb0a 010c 	add.w	r1, sl, ip
3418919c:	4460      	add	r0, ip
3418919e:	b3ca      	cbz	r2, 34189214 <_arm_radix4_butterfly_f16_mve+0x104>
341891a0:	e9dd 6703 	ldrd	r6, r7, [sp, #12]
341891a4:	4664      	mov	r4, ip
341891a6:	f042 e001 	dls	lr, r2
341891aa:	9d05      	ldr	r5, [sp, #20]
341891ac:	ed90 9e80 	vldrh.u16	q4, [r0, #0]
341891b0:	ed91 3e80 	vldrh.u16	q1, [r1, #0]
341891b4:	ef16 0d44 	vadd.f16	q0, q3, q2
341891b8:	ef36 6d44 	vsub.f16	q3, q3, q2
341891bc:	ef18 4d42 	vadd.f16	q2, q4, q1
341891c0:	ef32 2d48 	vsub.f16	q1, q1, q4
341891c4:	ef10 8d44 	vadd.f16	q4, q0, q2
341891c8:	ed84 9e80 	vstrh.16	q4, [r4, #0]
341891cc:	ef30 4d44 	vsub.f16	q2, q0, q2
341891d0:	ecb6 9e88 	vldrh.u16	q4, [r6], #16
341891d4:	fd86 0842 	vcadd.f16	q0, q3, q1, #270
341891d8:	fc86 6842 	vcadd.f16	q3, q3, q1, #90
341891dc:	ee38 2e04 	vcmul.f16	q1, q4, q2, #0
341891e0:	fda8 2844 	vcmla.f16	q1, q4, q2, #270
341891e4:	eca1 3e88 	vstrh.16	q1, [r1], #16
341891e8:	ecb5 3e88 	vldrh.u16	q1, [r5], #16
341891ec:	ee32 4e00 	vcmul.f16	q2, q1, q0, #0
341891f0:	fda2 4840 	vcmla.f16	q2, q1, q0, #270
341891f4:	ed83 5e80 	vstrh.16	q2, [r3, #0]
341891f8:	ecb7 3e88 	vldrh.u16	q1, [r7], #16
341891fc:	ee32 4e06 	vcmul.f16	q2, q1, q3, #0
34189200:	fda2 4846 	vcmla.f16	q2, q1, q3, #270
34189204:	eca0 5e88 	vstrh.16	q2, [r0], #16
34189208:	edb4 7e88 	vldrh.u16	q3, [r4, #16]!
3418920c:	edb3 5e88 	vldrh.u16	q2, [r3, #16]!
34189210:	f00f c035 	le	lr, 341891ac <_arm_radix4_butterfly_f16_mve+0x9c>
34189214:	f108 0801 	add.w	r8, r8, #1
34189218:	45d8      	cmp	r8, fp
3418921a:	44cc      	add	ip, r9
3418921c:	d1b5      	bne.n	3418918a <_arm_radix4_butterfly_f16_mve+0x7a>
3418921e:	e9dd 5006 	ldrd	r5, r0, [sp, #24]
34189222:	e9dd 1308 	ldrd	r1, r3, [sp, #32]
34189226:	10ad      	asrs	r5, r5, #2
34189228:	2d01      	cmp	r5, #1
3418922a:	4688      	mov	r8, r1
3418922c:	ea4f 0b8b 	mov.w	fp, fp, lsl #2
34189230:	f100 0004 	add.w	r0, r0, #4
34189234:	f73f af7f 	bgt.w	34189136 <_arm_radix4_butterfly_f16_mve+0x26>
34189238:	e9dd c60a 	ldrd	ip, r6, [sp, #40]	@ 0x28
3418923c:	4b1e      	ldr	r3, [pc, #120]	@ (341892b8 <_arm_radix4_butterfly_f16_mve+0x1a8>)
3418923e:	eea4 cb10 	vdup.32	q2, ip
34189242:	ed93 7f00 	vldrw.u32	q3, [r3, #0]
34189246:	ef24 4846 	vadd.i32	q2, q2, q3
3418924a:	ef24 6154 	vmov	q3, q2
3418924e:	fdb6 3e10 	vldrw.u32	q1, [q3, #64]!
34189252:	0936      	lsrs	r6, r6, #4
34189254:	f046 e001 	dls	lr, r6
34189258:	fdb4 3e10 	vldrw.u32	q1, [q2, #64]!
3418925c:	fd96 be02 	vldrw.u32	q5, [q3, #8]
34189260:	fd96 fe01 	vldrw.u32	q7, [q3, #4]
34189264:	fd96 5e03 	vldrw.u32	q2, [q3, #12]
34189268:	ef12 cd4a 	vadd.f16	q6, q1, q5
3418926c:	ef32 0d4a 	vsub.f16	q0, q1, q5
34189270:	ef14 8d4e 	vadd.f16	q4, q2, q7
34189274:	ef26 a156 	vmov	q5, q3
34189278:	ef3e 4d44 	vsub.f16	q2, q7, q2
3418927c:	fdba 3e10 	vldrw.u32	q1, [q5, #64]!
34189280:	ef1c ed48 	vadd.f16	q7, q6, q4
34189284:	fdb6 be10 	vldrw.u32	q5, [q3, #64]!
34189288:	ef3c 8d48 	vsub.f16	q4, q6, q4
3418928c:	fd80 c844 	vcadd.f16	q6, q0, q2, #270
34189290:	fc80 0844 	vcadd.f16	q0, q0, q2, #90
34189294:	fd06 fe10 	vstrw.32	q7, [q3, #-64]
34189298:	fd96 be02 	vldrw.u32	q5, [q3, #8]
3418929c:	fd06 9e0f 	vstrw.32	q4, [q3, #-60]
341892a0:	fd06 de0e 	vstrw.32	q6, [q3, #-56]
341892a4:	fd06 1e0d 	vstrw.32	q0, [q3, #-52]
341892a8:	f00f c027 	le	lr, 34189260 <_arm_radix4_butterfly_f16_mve+0x150>
341892ac:	b00d      	add	sp, #52	@ 0x34
341892ae:	ecbd 8b10 	vpop	{d8-d15}
341892b2:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341892b6:	bf00      	nop
341892b8:	3418c750 	.word	0x3418c750

341892bc <arm_cfft_f16>:
341892bc:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
341892c0:	2a01      	cmp	r2, #1
341892c2:	460c      	mov	r4, r1
341892c4:	ed2d 8b0c 	vpush	{d8-d13}
341892c8:	4606      	mov	r6, r0
341892ca:	461f      	mov	r7, r3
341892cc:	8801      	ldrh	r1, [r0, #0]
341892ce:	f000 80c5 	beq.w	3418945c <arm_cfft_f16+0x1a0>
341892d2:	f5b1 7f80 	cmp.w	r1, #256	@ 0x100
341892d6:	f000 80e0 	beq.w	3418949a <arm_cfft_f16+0x1de>
341892da:	d911      	bls.n	34189300 <arm_cfft_f16+0x44>
341892dc:	f5b1 6f00 	cmp.w	r1, #2048	@ 0x800
341892e0:	d018      	beq.n	34189314 <arm_cfft_f16+0x58>
341892e2:	f200 80d6 	bhi.w	34189492 <arm_cfft_f16+0x1d6>
341892e6:	f5b1 7f00 	cmp.w	r1, #512	@ 0x200
341892ea:	d013      	beq.n	34189314 <arm_cfft_f16+0x58>
341892ec:	f5b1 6f80 	cmp.w	r1, #1024	@ 0x400
341892f0:	f000 80d3 	beq.w	3418949a <arm_cfft_f16+0x1de>
341892f4:	2f00      	cmp	r7, #0
341892f6:	d140      	bne.n	3418937a <arm_cfft_f16+0xbe>
341892f8:	ecbd 8b0c 	vpop	{d8-d13}
341892fc:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
34189300:	2940      	cmp	r1, #64	@ 0x40
34189302:	f000 80ca 	beq.w	3418949a <arm_cfft_f16+0x1de>
34189306:	f200 80dc 	bhi.w	341894c2 <arm_cfft_f16+0x206>
3418930a:	2910      	cmp	r1, #16
3418930c:	f000 80c5 	beq.w	3418949a <arm_cfft_f16+0x1de>
34189310:	2920      	cmp	r1, #32
34189312:	d1ef      	bne.n	341892f4 <arm_cfft_f16+0x38>
34189314:	ea4f 0ed1 	mov.w	lr, r1, lsr #3
34189318:	ea4f 1e0e 	mov.w	lr, lr, lsl #4
3418931c:	f1ae 0e10 	sub.w	lr, lr, #16
34189320:	ea4f 1e1e 	mov.w	lr, lr, lsr #4
34189324:	eb04 0541 	add.w	r5, r4, r1, lsl #1
34189328:	f10e 0e01 	add.w	lr, lr, #1
3418932c:	ea4f 0851 	mov.w	r8, r1, lsr #1
34189330:	f04e e001 	dls	lr, lr
34189334:	4628      	mov	r0, r5
34189336:	4621      	mov	r1, r4
34189338:	6873      	ldr	r3, [r6, #4]
3418933a:	ed90 5e80 	vldrh.u16	q2, [r0, #0]
3418933e:	ed91 7e80 	vldrh.u16	q3, [r1, #0]
34189342:	ecb3 3e88 	vldrh.u16	q1, [r3], #16
34189346:	ef36 0d44 	vsub.f16	q0, q3, q2
3418934a:	ef16 6d44 	vadd.f16	q3, q3, q2
3418934e:	ee32 4e00 	vcmul.f16	q2, q1, q0, #0
34189352:	fda2 4840 	vcmla.f16	q2, q1, q0, #270
34189356:	eca1 7e88 	vstrh.16	q3, [r1], #16
3418935a:	eca0 5e88 	vstrh.16	q2, [r0], #16
3418935e:	f00f c015 	le	lr, 3418933a <arm_cfft_f16+0x7e>
34189362:	4642      	mov	r2, r8
34189364:	4621      	mov	r1, r4
34189366:	4630      	mov	r0, r6
34189368:	f7ff fed2 	bl	34189110 <_arm_radix4_butterfly_f16_mve>
3418936c:	4642      	mov	r2, r8
3418936e:	4629      	mov	r1, r5
34189370:	4630      	mov	r0, r6
34189372:	f7ff fecd 	bl	34189110 <_arm_radix4_butterfly_f16_mve>
34189376:	2f00      	cmp	r7, #0
34189378:	d0be      	beq.n	341892f8 <arm_cfft_f16+0x3c>
3418937a:	2301      	movs	r3, #1
3418937c:	68b0      	ldr	r0, [r6, #8]
3418937e:	eea0 3b30 	vdup.16	q0, r3
34189382:	ecb0 7e88 	vldrh.u16	q3, [r0], #16
34189386:	fe17 2e00 	vmullb.u16	q1, q3, q0
3418938a:	fe17 7e00 	vmullt.u16	q3, q3, q0
3418938e:	89b1      	ldrh	r1, [r6, #12]
34189390:	ff9d 2052 	vshr.u16	q1, q1, #3
34189394:	090d      	lsrs	r5, r1, #4
34189396:	ff9d 6056 	vshr.u16	q3, q3, #3
3418939a:	d02c      	beq.n	341893f6 <arm_cfft_f16+0x13a>
3418939c:	4602      	mov	r2, r0
3418939e:	f045 e001 	dls	lr, r5
341893a2:	4613      	mov	r3, r2
341893a4:	fc94 8f43 	vldrw.u32	q4, [r4, q1, uxtw #2]
341893a8:	ecb3 5e88 	vldrh.u16	q2, [r3], #16
341893ac:	fc94 af47 	vldrw.u32	q5, [r4, q3, uxtw #2]
341893b0:	ec84 af43 	vstrw.32	q5, [r4, q1, uxtw #2]
341893b4:	ec84 8f47 	vstrw.32	q4, [r4, q3, uxtw #2]
341893b8:	fe15 8e00 	vmullb.u16	q4, q2, q0
341893bc:	fe15 5e00 	vmullt.u16	q2, q2, q0
341893c0:	ed93 7e80 	vldrh.u16	q3, [r3, #0]
341893c4:	ff9d 8058 	vshr.u16	q4, q4, #3
341893c8:	ff9d 4054 	vshr.u16	q2, q2, #3
341893cc:	fe17 2e00 	vmullb.u16	q1, q3, q0
341893d0:	fc94 af49 	vldrw.u32	q5, [r4, q4, uxtw #2]
341893d4:	fc94 cf45 	vldrw.u32	q6, [r4, q2, uxtw #2]
341893d8:	fe17 7e00 	vmullt.u16	q3, q3, q0
341893dc:	ec84 cf49 	vstrw.32	q6, [r4, q4, uxtw #2]
341893e0:	ff9d 2052 	vshr.u16	q1, q1, #3
341893e4:	ff9d 6056 	vshr.u16	q3, q3, #3
341893e8:	ec84 af45 	vstrw.32	q5, [r4, q2, uxtw #2]
341893ec:	3220      	adds	r2, #32
341893ee:	f00f c029 	le	lr, 341893a2 <arm_cfft_f16+0xe6>
341893f2:	eb00 1045 	add.w	r0, r0, r5, lsl #5
341893f6:	f001 010f 	and.w	r1, r1, #15
341893fa:	2908      	cmp	r1, #8
341893fc:	d065      	beq.n	341894ca <arm_cfft_f16+0x20e>
341893fe:	290c      	cmp	r1, #12
34189400:	f47f af7a 	bne.w	341892f8 <arm_cfft_f16+0x3c>
34189404:	2304      	movs	r3, #4
34189406:	f013 e801 	vctp.16	r3
3418940a:	fc94 8f43 	vldrw.u32	q4, [r4, q1, uxtw #2]
3418940e:	fe71 0f4d 	vpst
34189412:	ed90 5e80 	vldrht.u16	q2, [r0, #0]
34189416:	fc94 af47 	vldrw.u32	q5, [r4, q3, uxtw #2]
3418941a:	eefd 3a10 	vmrs	r3, p0
3418941e:	ec84 af43 	vstrw.32	q5, [r4, q1, uxtw #2]
34189422:	ec84 8f47 	vstrw.32	q4, [r4, q3, uxtw #2]
34189426:	fe15 2e00 	vmullb.u16	q1, q2, q0
3418942a:	fe15 7e00 	vmullt.u16	q3, q2, q0
3418942e:	eeed 3a10 	vmsr	p0, r3
34189432:	ff9d 4052 	vshr.u16	q2, q1, #3
34189436:	ff9d 6056 	vshr.u16	q3, q3, #3
3418943a:	fe71 0f4d 	vpst
3418943e:	fc94 2f45 	vldrwt.u32	q1, [r4, q2, uxtw #2]
34189442:	fe71 0f4d 	vpst
34189446:	fc94 0f47 	vldrwt.u32	q0, [r4, q3, uxtw #2]
3418944a:	fe71 0f4d 	vpst
3418944e:	ec84 0f45 	vstrwt.32	q0, [r4, q2, uxtw #2]
34189452:	fe71 0f4d 	vpst
34189456:	ec84 2f47 	vstrwt.32	q1, [r4, q3, uxtw #2]
3418945a:	e74d      	b.n	341892f8 <arm_cfft_f16+0x3c>
3418945c:	f5b1 7f80 	cmp.w	r1, #256	@ 0x100
34189460:	f000 8090 	beq.w	34189584 <arm_cfft_f16+0x2c8>
34189464:	d91f      	bls.n	341894a6 <arm_cfft_f16+0x1ea>
34189466:	f5b1 6f00 	cmp.w	r1, #2048	@ 0x800
3418946a:	f000 8085 	beq.w	34189578 <arm_cfft_f16+0x2bc>
3418946e:	d874      	bhi.n	3418955a <arm_cfft_f16+0x29e>
34189470:	f5b1 7f00 	cmp.w	r1, #512	@ 0x200
34189474:	d07a      	beq.n	3418956c <arm_cfft_f16+0x2b0>
34189476:	f5b1 6f80 	cmp.w	r1, #1024	@ 0x400
3418947a:	f47f af3b 	bne.w	341892f4 <arm_cfft_f16+0x38>
3418947e:	f241 4300 	movw	r3, #5120	@ 0x1400
34189482:	ee00 3910 	vmov.f16	s0, r3
34189486:	460a      	mov	r2, r1
34189488:	4630      	mov	r0, r6
3418948a:	4621      	mov	r1, r4
3418948c:	f7ff fd58 	bl	34188f40 <_arm_radix4_butterfly_inverse_f16_mve>
34189490:	e730      	b.n	341892f4 <arm_cfft_f16+0x38>
34189492:	f5b1 5f80 	cmp.w	r1, #4096	@ 0x1000
34189496:	f47f af2d 	bne.w	341892f4 <arm_cfft_f16+0x38>
3418949a:	460a      	mov	r2, r1
3418949c:	4630      	mov	r0, r6
3418949e:	4621      	mov	r1, r4
341894a0:	f7ff fe36 	bl	34189110 <_arm_radix4_butterfly_f16_mve>
341894a4:	e726      	b.n	341892f4 <arm_cfft_f16+0x38>
341894a6:	2940      	cmp	r1, #64	@ 0x40
341894a8:	d076      	beq.n	34189598 <arm_cfft_f16+0x2dc>
341894aa:	d81a      	bhi.n	341894e2 <arm_cfft_f16+0x226>
341894ac:	2910      	cmp	r1, #16
341894ae:	d06e      	beq.n	3418958e <arm_cfft_f16+0x2d2>
341894b0:	2920      	cmp	r1, #32
341894b2:	f47f af1f 	bne.w	341892f4 <arm_cfft_f16+0x38>
341894b6:	f642 0300 	movw	r3, #10240	@ 0x2800
341894ba:	6840      	ldr	r0, [r0, #4]
341894bc:	ee0a 3910 	vmov.f16	s20, r3
341894c0:	e017      	b.n	341894f2 <arm_cfft_f16+0x236>
341894c2:	2980      	cmp	r1, #128	@ 0x80
341894c4:	f43f af26 	beq.w	34189314 <arm_cfft_f16+0x58>
341894c8:	e714      	b.n	341892f4 <arm_cfft_f16+0x38>
341894ca:	fc94 4f43 	vldrw.u32	q2, [r4, q1, uxtw #2]
341894ce:	fc94 0f47 	vldrw.u32	q0, [r4, q3, uxtw #2]
341894d2:	ec84 0f43 	vstrw.32	q0, [r4, q1, uxtw #2]
341894d6:	ec84 4f47 	vstrw.32	q2, [r4, q3, uxtw #2]
341894da:	ecbd 8b0c 	vpop	{d8-d13}
341894de:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
341894e2:	2980      	cmp	r1, #128	@ 0x80
341894e4:	f47f af06 	bne.w	341892f4 <arm_cfft_f16+0x38>
341894e8:	f242 0300 	movw	r3, #8192	@ 0x2000
341894ec:	ee0a 3910 	vmov.f16	s20, r3
341894f0:	6840      	ldr	r0, [r0, #4]
341894f2:	ea4f 0ed1 	mov.w	lr, r1, lsr #3
341894f6:	ea4f 1e0e 	mov.w	lr, lr, lsl #4
341894fa:	f1ae 0e10 	sub.w	lr, lr, #16
341894fe:	ea4f 1e1e 	mov.w	lr, lr, lsr #4
34189502:	eb04 0841 	add.w	r8, r4, r1, lsl #1
34189506:	f10e 0e01 	add.w	lr, lr, #1
3418950a:	084d      	lsrs	r5, r1, #1
3418950c:	f04e e001 	dls	lr, lr
34189510:	4641      	mov	r1, r8
34189512:	4623      	mov	r3, r4
34189514:	ed91 5e80 	vldrh.u16	q2, [r1, #0]
34189518:	ed93 7e80 	vldrh.u16	q3, [r3, #0]
3418951c:	ecb0 3e88 	vldrh.u16	q1, [r0], #16
34189520:	ef16 8d44 	vadd.f16	q4, q3, q2
34189524:	ef36 6d44 	vsub.f16	q3, q3, q2
34189528:	ee32 4e06 	vcmul.f16	q2, q1, q3, #0
3418952c:	fca2 4846 	vcmla.f16	q2, q1, q3, #90
34189530:	eca3 9e88 	vstrh.16	q4, [r3], #16
34189534:	eca1 5e88 	vstrh.16	q2, [r1], #16
34189538:	f00f c015 	le	lr, 34189514 <arm_cfft_f16+0x258>
3418953c:	eeb0 0a4a 	vmov.f32	s0, s20
34189540:	462a      	mov	r2, r5
34189542:	4621      	mov	r1, r4
34189544:	4630      	mov	r0, r6
34189546:	f7ff fcfb 	bl	34188f40 <_arm_radix4_butterfly_inverse_f16_mve>
3418954a:	eeb0 0a4a 	vmov.f32	s0, s20
3418954e:	462a      	mov	r2, r5
34189550:	4641      	mov	r1, r8
34189552:	4630      	mov	r0, r6
34189554:	f7ff fcf4 	bl	34188f40 <_arm_radix4_butterfly_inverse_f16_mve>
34189558:	e6cc      	b.n	341892f4 <arm_cfft_f16+0x38>
3418955a:	f5b1 5f80 	cmp.w	r1, #4096	@ 0x1000
3418955e:	f47f aec9 	bne.w	341892f4 <arm_cfft_f16+0x38>
34189562:	f640 4300 	movw	r3, #3072	@ 0xc00
34189566:	ee00 3910 	vmov.f16	s0, r3
3418956a:	e78c      	b.n	34189486 <arm_cfft_f16+0x1ca>
3418956c:	f641 0300 	movw	r3, #6144	@ 0x1800
34189570:	6840      	ldr	r0, [r0, #4]
34189572:	ee0a 3910 	vmov.f16	s20, r3
34189576:	e7bc      	b.n	341894f2 <arm_cfft_f16+0x236>
34189578:	f241 0300 	movw	r3, #4096	@ 0x1000
3418957c:	6840      	ldr	r0, [r0, #4]
3418957e:	ee0a 3910 	vmov.f16	s20, r3
34189582:	e7b6      	b.n	341894f2 <arm_cfft_f16+0x236>
34189584:	f641 4300 	movw	r3, #7168	@ 0x1c00
34189588:	ee00 3910 	vmov.f16	s0, r3
3418958c:	e77b      	b.n	34189486 <arm_cfft_f16+0x1ca>
3418958e:	f642 4300 	movw	r3, #11264	@ 0x2c00
34189592:	ee00 3910 	vmov.f16	s0, r3
34189596:	e776      	b.n	34189486 <arm_cfft_f16+0x1ca>
34189598:	f242 4300 	movw	r3, #9216	@ 0x2400
3418959c:	ee00 3910 	vmov.f16	s0, r3
341895a0:	e771      	b.n	34189486 <arm_cfft_f16+0x1ca>
341895a2:	bf00      	nop

341895a4 <_arm_radix4_butterfly_inverse_f32_mve>:
341895a4:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341895a8:	ed2d 8b10 	vpush	{d8-d15}
341895ac:	4616      	mov	r6, r2
341895ae:	460d      	mov	r5, r1
341895b0:	2400      	movs	r4, #0
341895b2:	0892      	lsrs	r2, r2, #2
341895b4:	b091      	sub	sp, #68	@ 0x44
341895b6:	4611      	mov	r1, r2
341895b8:	46b1      	mov	r9, r6
341895ba:	960e      	str	r6, [sp, #56]	@ 0x38
341895bc:	f04f 0b01 	mov.w	fp, #1
341895c0:	462e      	mov	r6, r5
341895c2:	ed8d 0a0f 	vstr	s0, [sp, #60]	@ 0x3c
341895c6:	4615      	mov	r5, r2
341895c8:	4602      	mov	r2, r0
341895ca:	4620      	mov	r0, r4
341895cc:	e9d2 3404 	ldrd	r3, r4, [r2, #16]
341895d0:	581f      	ldr	r7, [r3, r0]
341895d2:	69d3      	ldr	r3, [r2, #28]
341895d4:	f854 c000 	ldr.w	ip, [r4, r0]
341895d8:	eb03 0787 	add.w	r7, r3, r7, lsl #2
341895dc:	9706      	str	r7, [sp, #24]
341895de:	6a17      	ldr	r7, [r2, #32]
341895e0:	6994      	ldr	r4, [r2, #24]
341895e2:	eb07 038c 	add.w	r3, r7, ip, lsl #2
341895e6:	5824      	ldr	r4, [r4, r0]
341895e8:	9307      	str	r3, [sp, #28]
341895ea:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341895ec:	f1bb 0f00 	cmp.w	fp, #0
341895f0:	eb03 0384 	add.w	r3, r3, r4, lsl #2
341895f4:	9308      	str	r3, [sp, #32]
341895f6:	dd6d      	ble.n	341896d4 <_arm_radix4_butterfly_inverse_f32_mve+0x130>
341895f8:	46b4      	mov	ip, r6
341895fa:	f04f 0800 	mov.w	r8, #0
341895fe:	eb01 0441 	add.w	r4, r1, r1, lsl #1
34189602:	00cb      	lsls	r3, r1, #3
34189604:	00e4      	lsls	r4, r4, #3
34189606:	e9cd 1509 	strd	r1, r5, [sp, #36]	@ 0x24
3418960a:	e9cd 020b 	strd	r0, r2, [sp, #44]	@ 0x2c
3418960e:	9300      	str	r3, [sp, #0]
34189610:	9405      	str	r4, [sp, #20]
34189612:	084b      	lsrs	r3, r1, #1
34189614:	010c      	lsls	r4, r1, #4
34189616:	ea4f 0ac9 	mov.w	sl, r9, lsl #3
3418961a:	9404      	str	r4, [sp, #16]
3418961c:	eb06 1903 	add.w	r9, r6, r3, lsl #4
34189620:	960d      	str	r6, [sp, #52]	@ 0x34
34189622:	9a04      	ldr	r2, [sp, #16]
34189624:	9900      	ldr	r1, [sp, #0]
34189626:	9805      	ldr	r0, [sp, #20]
34189628:	4462      	add	r2, ip
3418962a:	ed9c 7f00 	vldrw.u32	q3, [ip, #0]
3418962e:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34189632:	4461      	add	r1, ip
34189634:	4460      	add	r0, ip
34189636:	2b00      	cmp	r3, #0
34189638:	d041      	beq.n	341896be <_arm_radix4_butterfly_inverse_f32_mve+0x11a>
3418963a:	e9dd 6707 	ldrd	r6, r7, [sp, #28]
3418963e:	eba9 0e0c 	sub.w	lr, r9, ip
34189642:	f1ae 0e10 	sub.w	lr, lr, #16
34189646:	ea4f 1e1e 	mov.w	lr, lr, lsr #4
3418964a:	f10e 0e01 	add.w	lr, lr, #1
3418964e:	f04e e001 	dls	lr, lr
34189652:	4664      	mov	r4, ip
34189654:	9d06      	ldr	r5, [sp, #24]
34189656:	ed90 9f00 	vldrw.u32	q4, [r0, #0]
3418965a:	ed91 3f00 	vldrw.u32	q1, [r1, #0]
3418965e:	ef06 0d44 	vadd.f32	q0, q3, q2
34189662:	ef26 6d44 	vsub.f32	q3, q3, q2
34189666:	ef08 4d42 	vadd.f32	q2, q4, q1
3418966a:	ef00 ad44 	vadd.f32	q5, q0, q2
3418966e:	ef22 2d48 	vsub.f32	q1, q1, q4
34189672:	ed84 bf00 	vstrw.32	q5, [r4, #0]
34189676:	ef20 4d44 	vsub.f32	q2, q0, q2
3418967a:	fc96 8842 	vcadd.f32	q4, q3, q1, #90
3418967e:	fd96 0842 	vcadd.f32	q0, q3, q1, #270
34189682:	ecb6 3f04 	vldrw.u32	q1, [r6], #16
34189686:	fe32 6e04 	vcmul.f32	q3, q1, q2, #0
3418968a:	fcb2 6844 	vcmla.f32	q3, q1, q2, #90
3418968e:	eca1 7f04 	vstrw.32	q3, [r1], #16
34189692:	ecb5 5f04 	vldrw.u32	q2, [r5], #16
34189696:	fe34 6e08 	vcmul.f32	q3, q2, q4, #0
3418969a:	fcb4 6848 	vcmla.f32	q3, q2, q4, #90
3418969e:	ed82 7f00 	vstrw.32	q3, [r2, #0]
341896a2:	ecb7 5f04 	vldrw.u32	q2, [r7], #16
341896a6:	fe34 6e00 	vcmul.f32	q3, q2, q0, #0
341896aa:	fcb4 6840 	vcmla.f32	q3, q2, q0, #90
341896ae:	eca0 7f04 	vstrw.32	q3, [r0], #16
341896b2:	edb4 7f04 	vldrw.u32	q3, [r4, #16]!
341896b6:	edb2 5f04 	vldrw.u32	q2, [r2, #16]!
341896ba:	f00f c035 	le	lr, 34189656 <_arm_radix4_butterfly_inverse_f32_mve+0xb2>
341896be:	f108 0801 	add.w	r8, r8, #1
341896c2:	45d8      	cmp	r8, fp
341896c4:	44d4      	add	ip, sl
341896c6:	44d1      	add	r9, sl
341896c8:	d1ab      	bne.n	34189622 <_arm_radix4_butterfly_inverse_f32_mve+0x7e>
341896ca:	e9dd 1509 	ldrd	r1, r5, [sp, #36]	@ 0x24
341896ce:	e9dd 020b 	ldrd	r0, r2, [sp, #44]	@ 0x2c
341896d2:	9e0d      	ldr	r6, [sp, #52]	@ 0x34
341896d4:	10ad      	asrs	r5, r5, #2
341896d6:	2d01      	cmp	r5, #1
341896d8:	4689      	mov	r9, r1
341896da:	ea4f 0391 	mov.w	r3, r1, lsr #2
341896de:	ea4f 0b8b 	mov.w	fp, fp, lsl #2
341896e2:	f100 0004 	add.w	r0, r0, #4
341896e6:	dd01      	ble.n	341896ec <_arm_radix4_butterfly_inverse_f32_mve+0x148>
341896e8:	4619      	mov	r1, r3
341896ea:	e76f      	b.n	341895cc <_arm_radix4_butterfly_inverse_f32_mve+0x28>
341896ec:	4635      	mov	r5, r6
341896ee:	4b27      	ldr	r3, [pc, #156]	@ (3418978c <_arm_radix4_butterfly_inverse_f32_mve+0x1e8>)
341896f0:	eea4 5b10 	vdup.32	q2, r5
341896f4:	ed93 7f00 	vldrw.u32	q3, [r3, #0]
341896f8:	ef24 4846 	vadd.i32	q2, q2, q3
341896fc:	ef24 6154 	vmov	q3, q2
34189700:	fdb6 3e10 	vldrw.u32	q1, [q3, #64]!
34189704:	9e0e      	ldr	r6, [sp, #56]	@ 0x38
34189706:	980f      	ldr	r0, [sp, #60]	@ 0x3c
34189708:	08f6      	lsrs	r6, r6, #3
3418970a:	f046 e001 	dls	lr, r6
3418970e:	fdb4 9e10 	vldrw.u32	q4, [q2, #64]!
34189712:	eea0 0b10 	vdup.32	q0, r0
34189716:	fd96 be04 	vldrw.u32	q5, [q3, #16]
3418971a:	fd96 fe06 	vldrw.u32	q7, [q3, #24]
3418971e:	ef28 4d4a 	vsub.f32	q2, q4, q5
34189722:	fd96 3e02 	vldrw.u32	q1, [q3, #8]
34189726:	ed8d 5f00 	vstrw.32	q2, [sp, #0]
3418972a:	ef08 cd4a 	vadd.f32	q6, q4, q5
3418972e:	ef0e 4d42 	vadd.f32	q2, q7, q1
34189732:	ef26 a156 	vmov	q5, q3
34189736:	ef22 2d4e 	vsub.f32	q1, q1, q7
3418973a:	ef0c ed44 	vadd.f32	q7, q6, q2
3418973e:	ef2c 4d44 	vsub.f32	q2, q6, q2
34189742:	fdba 9e10 	vldrw.u32	q4, [q5, #64]!
34189746:	ff0e ed50 	vmul.f32	q7, q7, q0
3418974a:	fdb6 be10 	vldrw.u32	q5, [q3, #64]!
3418974e:	ff04 4d50 	vmul.f32	q2, q2, q0
34189752:	fd06 fe10 	vstrw.32	q7, [q3, #-64]
34189756:	fd06 5e0e 	vstrw.32	q2, [q3, #-56]
3418975a:	ed9d 5f00 	vldrw.u32	q2, [sp, #0]
3418975e:	ef24 e154 	vmov	q7, q2
34189762:	fc94 c842 	vcadd.f32	q6, q2, q1, #90
34189766:	fd9e 4842 	vcadd.f32	q2, q7, q1, #270
3418976a:	ff0c cd50 	vmul.f32	q6, q6, q0
3418976e:	ff04 4d50 	vmul.f32	q2, q2, q0
34189772:	fd06 de0c 	vstrw.32	q6, [q3, #-48]
34189776:	fd96 be04 	vldrw.u32	q5, [q3, #16]
3418977a:	fd06 5e0a 	vstrw.32	q2, [q3, #-40]
3418977e:	f00f c035 	le	lr, 3418971a <_arm_radix4_butterfly_inverse_f32_mve+0x176>
34189782:	b011      	add	sp, #68	@ 0x44
34189784:	ecbd 8b10 	vpop	{d8-d15}
34189788:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418978c:	3418c780 	.word	0x3418c780

34189790 <_arm_radix4_butterfly_f32_mve>:
34189790:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189794:	ed2d 8b10 	vpush	{d8-d15}
34189798:	4616      	mov	r6, r2
3418979a:	460d      	mov	r5, r1
3418979c:	4603      	mov	r3, r0
3418979e:	2400      	movs	r4, #0
341897a0:	0892      	lsrs	r2, r2, #2
341897a2:	b08d      	sub	sp, #52	@ 0x34
341897a4:	4611      	mov	r1, r2
341897a6:	46b1      	mov	r9, r6
341897a8:	960b      	str	r6, [sp, #44]	@ 0x2c
341897aa:	f04f 0b01 	mov.w	fp, #1
341897ae:	462e      	mov	r6, r5
341897b0:	4620      	mov	r0, r4
341897b2:	4615      	mov	r5, r2
341897b4:	461a      	mov	r2, r3
341897b6:	e9d2 3404 	ldrd	r3, r4, [r2, #16]
341897ba:	581f      	ldr	r7, [r3, r0]
341897bc:	69d3      	ldr	r3, [r2, #28]
341897be:	f854 c000 	ldr.w	ip, [r4, r0]
341897c2:	eb03 0787 	add.w	r7, r3, r7, lsl #2
341897c6:	6a13      	ldr	r3, [r2, #32]
341897c8:	6994      	ldr	r4, [r2, #24]
341897ca:	eb03 038c 	add.w	r3, r3, ip, lsl #2
341897ce:	5824      	ldr	r4, [r4, r0]
341897d0:	9304      	str	r3, [sp, #16]
341897d2:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341897d4:	f1bb 0f00 	cmp.w	fp, #0
341897d8:	eb03 0384 	add.w	r3, r3, r4, lsl #2
341897dc:	9703      	str	r7, [sp, #12]
341897de:	9305      	str	r3, [sp, #20]
341897e0:	dd6d      	ble.n	341898be <_arm_radix4_butterfly_f32_mve+0x12e>
341897e2:	46b4      	mov	ip, r6
341897e4:	f04f 0800 	mov.w	r8, #0
341897e8:	00cc      	lsls	r4, r1, #3
341897ea:	9400      	str	r4, [sp, #0]
341897ec:	eb01 0441 	add.w	r4, r1, r1, lsl #1
341897f0:	00e4      	lsls	r4, r4, #3
341897f2:	e9cd 1506 	strd	r1, r5, [sp, #24]
341897f6:	e9cd 0208 	strd	r0, r2, [sp, #32]
341897fa:	084b      	lsrs	r3, r1, #1
341897fc:	9402      	str	r4, [sp, #8]
341897fe:	010c      	lsls	r4, r1, #4
34189800:	ea4f 0ac9 	mov.w	sl, r9, lsl #3
34189804:	9401      	str	r4, [sp, #4]
34189806:	eb06 1903 	add.w	r9, r6, r3, lsl #4
3418980a:	960a      	str	r6, [sp, #40]	@ 0x28
3418980c:	9a01      	ldr	r2, [sp, #4]
3418980e:	9900      	ldr	r1, [sp, #0]
34189810:	9802      	ldr	r0, [sp, #8]
34189812:	4462      	add	r2, ip
34189814:	ed9c 7f00 	vldrw.u32	q3, [ip, #0]
34189818:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
3418981c:	4461      	add	r1, ip
3418981e:	4460      	add	r0, ip
34189820:	2b00      	cmp	r3, #0
34189822:	d041      	beq.n	341898a8 <_arm_radix4_butterfly_f32_mve+0x118>
34189824:	e9dd 6704 	ldrd	r6, r7, [sp, #16]
34189828:	eba9 0e0c 	sub.w	lr, r9, ip
3418982c:	f1ae 0e10 	sub.w	lr, lr, #16
34189830:	ea4f 1e1e 	mov.w	lr, lr, lsr #4
34189834:	f10e 0e01 	add.w	lr, lr, #1
34189838:	f04e e001 	dls	lr, lr
3418983c:	4664      	mov	r4, ip
3418983e:	9d03      	ldr	r5, [sp, #12]
34189840:	ed90 9f00 	vldrw.u32	q4, [r0, #0]
34189844:	ed91 3f00 	vldrw.u32	q1, [r1, #0]
34189848:	ef06 0d44 	vadd.f32	q0, q3, q2
3418984c:	ef26 6d44 	vsub.f32	q3, q3, q2
34189850:	ef08 4d42 	vadd.f32	q2, q4, q1
34189854:	ef00 ad44 	vadd.f32	q5, q0, q2
34189858:	ef22 2d48 	vsub.f32	q1, q1, q4
3418985c:	ed84 bf00 	vstrw.32	q5, [r4, #0]
34189860:	ef20 4d44 	vsub.f32	q2, q0, q2
34189864:	fd96 8842 	vcadd.f32	q4, q3, q1, #270
34189868:	fc96 0842 	vcadd.f32	q0, q3, q1, #90
3418986c:	ecb6 3f04 	vldrw.u32	q1, [r6], #16
34189870:	fe32 6e04 	vcmul.f32	q3, q1, q2, #0
34189874:	fdb2 6844 	vcmla.f32	q3, q1, q2, #270
34189878:	eca1 7f04 	vstrw.32	q3, [r1], #16
3418987c:	ecb5 5f04 	vldrw.u32	q2, [r5], #16
34189880:	fe34 6e08 	vcmul.f32	q3, q2, q4, #0
34189884:	fdb4 6848 	vcmla.f32	q3, q2, q4, #270
34189888:	ed82 7f00 	vstrw.32	q3, [r2, #0]
3418988c:	ecb7 5f04 	vldrw.u32	q2, [r7], #16
34189890:	fe34 6e00 	vcmul.f32	q3, q2, q0, #0
34189894:	fdb4 6840 	vcmla.f32	q3, q2, q0, #270
34189898:	eca0 7f04 	vstrw.32	q3, [r0], #16
3418989c:	edb4 7f04 	vldrw.u32	q3, [r4, #16]!
341898a0:	edb2 5f04 	vldrw.u32	q2, [r2, #16]!
341898a4:	f00f c035 	le	lr, 34189840 <_arm_radix4_butterfly_f32_mve+0xb0>
341898a8:	f108 0801 	add.w	r8, r8, #1
341898ac:	45d8      	cmp	r8, fp
341898ae:	44d4      	add	ip, sl
341898b0:	44d1      	add	r9, sl
341898b2:	d1ab      	bne.n	3418980c <_arm_radix4_butterfly_f32_mve+0x7c>
341898b4:	e9dd 1506 	ldrd	r1, r5, [sp, #24]
341898b8:	e9dd 0208 	ldrd	r0, r2, [sp, #32]
341898bc:	9e0a      	ldr	r6, [sp, #40]	@ 0x28
341898be:	10ad      	asrs	r5, r5, #2
341898c0:	2d01      	cmp	r5, #1
341898c2:	4689      	mov	r9, r1
341898c4:	ea4f 0391 	mov.w	r3, r1, lsr #2
341898c8:	ea4f 0b8b 	mov.w	fp, fp, lsl #2
341898cc:	f100 0004 	add.w	r0, r0, #4
341898d0:	dd01      	ble.n	341898d6 <_arm_radix4_butterfly_f32_mve+0x146>
341898d2:	4619      	mov	r1, r3
341898d4:	e76f      	b.n	341897b6 <_arm_radix4_butterfly_f32_mve+0x26>
341898d6:	4635      	mov	r5, r6
341898d8:	4b1e      	ldr	r3, [pc, #120]	@ (34189954 <_arm_radix4_butterfly_f32_mve+0x1c4>)
341898da:	eea4 5b10 	vdup.32	q2, r5
341898de:	ed93 7f00 	vldrw.u32	q3, [r3, #0]
341898e2:	ef24 4846 	vadd.i32	q2, q2, q3
341898e6:	ef24 6154 	vmov	q3, q2
341898ea:	fdb6 3e10 	vldrw.u32	q1, [q3, #64]!
341898ee:	9e0b      	ldr	r6, [sp, #44]	@ 0x2c
341898f0:	fdb4 9e10 	vldrw.u32	q4, [q2, #64]!
341898f4:	08f6      	lsrs	r6, r6, #3
341898f6:	f046 e001 	dls	lr, r6
341898fa:	fd96 1e04 	vldrw.u32	q0, [q3, #16]
341898fe:	fd96 fe02 	vldrw.u32	q7, [q3, #8]
34189902:	fd96 5e06 	vldrw.u32	q2, [q3, #24]
34189906:	ef08 cd40 	vadd.f32	q6, q4, q0
3418990a:	ef28 ad40 	vsub.f32	q5, q4, q0
3418990e:	ef04 2d4e 	vadd.f32	q1, q2, q7
34189912:	ef26 0156 	vmov	q0, q3
34189916:	ef2e 4d44 	vsub.f32	q2, q7, q2
3418991a:	fdb0 9e10 	vldrw.u32	q4, [q0, #64]!
3418991e:	ef0c ed42 	vadd.f32	q7, q6, q1
34189922:	fdb6 1e10 	vldrw.u32	q0, [q3, #64]!
34189926:	ef2c 2d42 	vsub.f32	q1, q6, q1
3418992a:	fd06 fe10 	vstrw.32	q7, [q3, #-64]
3418992e:	fc9a c844 	vcadd.f32	q6, q5, q2, #90
34189932:	fd9a e844 	vcadd.f32	q7, q5, q2, #270
34189936:	fd06 3e0e 	vstrw.32	q1, [q3, #-56]
3418993a:	fd96 1e04 	vldrw.u32	q0, [q3, #16]
3418993e:	fd06 fe0c 	vstrw.32	q7, [q3, #-48]
34189942:	fd06 de0a 	vstrw.32	q6, [q3, #-40]
34189946:	f00f c027 	le	lr, 341898fe <_arm_radix4_butterfly_f32_mve+0x16e>
3418994a:	b00d      	add	sp, #52	@ 0x34
3418994c:	ecbd 8b10 	vpop	{d8-d15}
34189950:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34189954:	3418c770 	.word	0x3418c770

34189958 <arm_cfft_f32>:
34189958:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418995c:	2a01      	cmp	r2, #1
3418995e:	ed2d 8b0c 	vpush	{d8-d13}
34189962:	4606      	mov	r6, r0
34189964:	460c      	mov	r4, r1
34189966:	461f      	mov	r7, r3
34189968:	8805      	ldrh	r5, [r0, #0]
3418996a:	f000 8092 	beq.w	34189a92 <arm_cfft_f32+0x13a>
3418996e:	f5b5 7f80 	cmp.w	r5, #256	@ 0x100
34189972:	f000 80a9 	beq.w	34189ac8 <arm_cfft_f32+0x170>
34189976:	d911      	bls.n	3418999c <arm_cfft_f32+0x44>
34189978:	f5b5 6f00 	cmp.w	r5, #2048	@ 0x800
3418997c:	d018      	beq.n	341899b0 <arm_cfft_f32+0x58>
3418997e:	f200 809f 	bhi.w	34189ac0 <arm_cfft_f32+0x168>
34189982:	f5b5 7f00 	cmp.w	r5, #512	@ 0x200
34189986:	d013      	beq.n	341899b0 <arm_cfft_f32+0x58>
34189988:	f5b5 6f80 	cmp.w	r5, #1024	@ 0x400
3418998c:	f000 809c 	beq.w	34189ac8 <arm_cfft_f32+0x170>
34189990:	2f00      	cmp	r7, #0
34189992:	d141      	bne.n	34189a18 <arm_cfft_f32+0xc0>
34189994:	ecbd 8b0c 	vpop	{d8-d13}
34189998:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418999c:	2d40      	cmp	r5, #64	@ 0x40
3418999e:	f000 8093 	beq.w	34189ac8 <arm_cfft_f32+0x170>
341899a2:	f200 80a3 	bhi.w	34189aec <arm_cfft_f32+0x194>
341899a6:	2d10      	cmp	r5, #16
341899a8:	f000 808e 	beq.w	34189ac8 <arm_cfft_f32+0x170>
341899ac:	2d20      	cmp	r5, #32
341899ae:	d1ef      	bne.n	34189990 <arm_cfft_f32+0x38>
341899b0:	ea4f 0e95 	mov.w	lr, r5, lsr #2
341899b4:	ea4f 1e0e 	mov.w	lr, lr, lsl #4
341899b8:	f1ae 0e10 	sub.w	lr, lr, #16
341899bc:	ea4f 1e1e 	mov.w	lr, lr, lsr #4
341899c0:	ea4f 0855 	mov.w	r8, r5, lsr #1
341899c4:	f10e 0e01 	add.w	lr, lr, #1
341899c8:	eb04 0585 	add.w	r5, r4, r5, lsl #2
341899cc:	f04e e001 	dls	lr, lr
341899d0:	46a4      	mov	ip, r4
341899d2:	4629      	mov	r1, r5
341899d4:	6873      	ldr	r3, [r6, #4]
341899d6:	ed91 5f00 	vldrw.u32	q2, [r1, #0]
341899da:	4660      	mov	r0, ip
341899dc:	ecbc 7f04 	vldrw.u32	q3, [ip], #16
341899e0:	ecb3 3f04 	vldrw.u32	q1, [r3], #16
341899e4:	ef26 0d44 	vsub.f32	q0, q3, q2
341899e8:	ef06 6d44 	vadd.f32	q3, q3, q2
341899ec:	fe32 4e00 	vcmul.f32	q2, q1, q0, #0
341899f0:	fdb2 4840 	vcmla.f32	q2, q1, q0, #270
341899f4:	ed80 7f00 	vstrw.32	q3, [r0, #0]
341899f8:	eca1 5f04 	vstrw.32	q2, [r1], #16
341899fc:	f00f c815 	le	lr, 341899d6 <arm_cfft_f32+0x7e>
34189a00:	4642      	mov	r2, r8
34189a02:	4621      	mov	r1, r4
34189a04:	4630      	mov	r0, r6
34189a06:	f7ff fec3 	bl	34189790 <_arm_radix4_butterfly_f32_mve>
34189a0a:	4642      	mov	r2, r8
34189a0c:	4629      	mov	r1, r5
34189a0e:	4630      	mov	r0, r6
34189a10:	f7ff febe 	bl	34189790 <_arm_radix4_butterfly_f32_mve>
34189a14:	2f00      	cmp	r7, #0
34189a16:	d0bd      	beq.n	34189994 <arm_cfft_f32+0x3c>
34189a18:	2301      	movs	r3, #1
34189a1a:	68b2      	ldr	r2, [r6, #8]
34189a1c:	eea6 3b10 	vdup.32	q3, r3
34189a20:	fcba 0f04 	vldrh.u32	q0, [r2], #8
34189a24:	89b1      	ldrh	r1, [r6, #12]
34189a26:	fe21 2e06 	vmullb.u32	q1, q0, q3
34189a2a:	08cb      	lsrs	r3, r1, #3
34189a2c:	fe21 5e06 	vmullt.u32	q2, q0, q3
34189a30:	d021      	beq.n	34189a76 <arm_cfft_f32+0x11e>
34189a32:	f043 e001 	dls	lr, r3
34189a36:	fc94 0fd2 	vldrd.u64	q0, [r4, q1]
34189a3a:	fc94 8fd4 	vldrd.u64	q4, [r4, q2]
34189a3e:	4613      	mov	r3, r2
34189a40:	fcbb cf04 	vldrh.u32	q6, [r3], #8
34189a44:	ec84 8fd2 	vstrd.64	q4, [r4, q1]
34189a48:	ec84 0fd4 	vstrd.64	q0, [r4, q2]
34189a4c:	fe2d 8e06 	vmullb.u32	q4, q6, q3
34189a50:	fd9b af00 	vldrh.u32	q5, [r3, #0]
34189a54:	fe2d 1e06 	vmullt.u32	q0, q6, q3
34189a58:	fe2b 2e06 	vmullb.u32	q1, q5, q3
34189a5c:	fc94 cfd0 	vldrd.u64	q6, [r4, q0]
34189a60:	fe2b 5e06 	vmullt.u32	q2, q5, q3
34189a64:	fc94 afd8 	vldrd.u64	q5, [r4, q4]
34189a68:	3210      	adds	r2, #16
34189a6a:	ec84 cfd8 	vstrd.64	q6, [r4, q4]
34189a6e:	ec84 afd0 	vstrd.64	q5, [r4, q0]
34189a72:	f00f c021 	le	lr, 34189a36 <arm_cfft_f32+0xde>
34189a76:	074b      	lsls	r3, r1, #29
34189a78:	d08c      	beq.n	34189994 <arm_cfft_f32+0x3c>
34189a7a:	fc94 6fd2 	vldrd.u64	q3, [r4, q1]
34189a7e:	fc94 0fd4 	vldrd.u64	q0, [r4, q2]
34189a82:	ec84 0fd2 	vstrd.64	q0, [r4, q1]
34189a86:	ec84 6fd4 	vstrd.64	q3, [r4, q2]
34189a8a:	ecbd 8b0c 	vpop	{d8-d13}
34189a8e:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
34189a92:	f5b5 7f80 	cmp.w	r5, #256	@ 0x100
34189a96:	d078      	beq.n	34189b8a <arm_cfft_f32+0x232>
34189a98:	d91c      	bls.n	34189ad4 <arm_cfft_f32+0x17c>
34189a9a:	f5b5 6f00 	cmp.w	r5, #2048	@ 0x800
34189a9e:	d070      	beq.n	34189b82 <arm_cfft_f32+0x22a>
34189aa0:	d864      	bhi.n	34189b6c <arm_cfft_f32+0x214>
34189aa2:	f5b5 7f00 	cmp.w	r5, #512	@ 0x200
34189aa6:	d068      	beq.n	34189b7a <arm_cfft_f32+0x222>
34189aa8:	f5b5 6f80 	cmp.w	r5, #1024	@ 0x400
34189aac:	f47f af70 	bne.w	34189990 <arm_cfft_f32+0x38>
34189ab0:	ed9f 0a3a 	vldr	s0, [pc, #232]	@ 34189b9c <arm_cfft_f32+0x244>
34189ab4:	462a      	mov	r2, r5
34189ab6:	4621      	mov	r1, r4
34189ab8:	4630      	mov	r0, r6
34189aba:	f7ff fd73 	bl	341895a4 <_arm_radix4_butterfly_inverse_f32_mve>
34189abe:	e767      	b.n	34189990 <arm_cfft_f32+0x38>
34189ac0:	f5b5 5f80 	cmp.w	r5, #4096	@ 0x1000
34189ac4:	f47f af64 	bne.w	34189990 <arm_cfft_f32+0x38>
34189ac8:	462a      	mov	r2, r5
34189aca:	4621      	mov	r1, r4
34189acc:	4630      	mov	r0, r6
34189ace:	f7ff fe5f 	bl	34189790 <_arm_radix4_butterfly_f32_mve>
34189ad2:	e75d      	b.n	34189990 <arm_cfft_f32+0x38>
34189ad4:	2d40      	cmp	r5, #64	@ 0x40
34189ad6:	d05e      	beq.n	34189b96 <arm_cfft_f32+0x23e>
34189ad8:	d80c      	bhi.n	34189af4 <arm_cfft_f32+0x19c>
34189ada:	2d10      	cmp	r5, #16
34189adc:	d058      	beq.n	34189b90 <arm_cfft_f32+0x238>
34189ade:	2d20      	cmp	r5, #32
34189ae0:	f47f af56 	bne.w	34189990 <arm_cfft_f32+0x38>
34189ae4:	ed9f aa2e 	vldr	s20, [pc, #184]	@ 34189ba0 <arm_cfft_f32+0x248>
34189ae8:	6840      	ldr	r0, [r0, #4]
34189aea:	e009      	b.n	34189b00 <arm_cfft_f32+0x1a8>
34189aec:	2d80      	cmp	r5, #128	@ 0x80
34189aee:	f43f af5f 	beq.w	341899b0 <arm_cfft_f32+0x58>
34189af2:	e74d      	b.n	34189990 <arm_cfft_f32+0x38>
34189af4:	2d80      	cmp	r5, #128	@ 0x80
34189af6:	f47f af4b 	bne.w	34189990 <arm_cfft_f32+0x38>
34189afa:	ed9f aa2a 	vldr	s20, [pc, #168]	@ 34189ba4 <arm_cfft_f32+0x24c>
34189afe:	6840      	ldr	r0, [r0, #4]
34189b00:	ea4f 0e95 	mov.w	lr, r5, lsr #2
34189b04:	ea4f 1e0e 	mov.w	lr, lr, lsl #4
34189b08:	f1ae 0e10 	sub.w	lr, lr, #16
34189b0c:	ea4f 1e1e 	mov.w	lr, lr, lsr #4
34189b10:	ea4f 0855 	mov.w	r8, r5, lsr #1
34189b14:	f10e 0e01 	add.w	lr, lr, #1
34189b18:	eb04 0585 	add.w	r5, r4, r5, lsl #2
34189b1c:	f04e e001 	dls	lr, lr
34189b20:	4621      	mov	r1, r4
34189b22:	462b      	mov	r3, r5
34189b24:	ed93 9f00 	vldrw.u32	q4, [r3, #0]
34189b28:	468c      	mov	ip, r1
34189b2a:	ecb1 7f04 	vldrw.u32	q3, [r1], #16
34189b2e:	ecb0 5f04 	vldrw.u32	q2, [r0], #16
34189b32:	ef26 2d48 	vsub.f32	q1, q3, q4
34189b36:	ef06 6d48 	vadd.f32	q3, q3, q4
34189b3a:	ed8c 7f00 	vstrw.32	q3, [ip, #0]
34189b3e:	fe34 6e02 	vcmul.f32	q3, q2, q1, #0
34189b42:	fcb4 6842 	vcmla.f32	q3, q2, q1, #90
34189b46:	eca3 7f04 	vstrw.32	q3, [r3], #16
34189b4a:	f00f c815 	le	lr, 34189b24 <arm_cfft_f32+0x1cc>
34189b4e:	eeb0 0a4a 	vmov.f32	s0, s20
34189b52:	4642      	mov	r2, r8
34189b54:	4621      	mov	r1, r4
34189b56:	4630      	mov	r0, r6
34189b58:	f7ff fd24 	bl	341895a4 <_arm_radix4_butterfly_inverse_f32_mve>
34189b5c:	eeb0 0a4a 	vmov.f32	s0, s20
34189b60:	4642      	mov	r2, r8
34189b62:	4629      	mov	r1, r5
34189b64:	4630      	mov	r0, r6
34189b66:	f7ff fd1d 	bl	341895a4 <_arm_radix4_butterfly_inverse_f32_mve>
34189b6a:	e711      	b.n	34189990 <arm_cfft_f32+0x38>
34189b6c:	f5b5 5f80 	cmp.w	r5, #4096	@ 0x1000
34189b70:	f47f af0e 	bne.w	34189990 <arm_cfft_f32+0x38>
34189b74:	ed9f 0a0c 	vldr	s0, [pc, #48]	@ 34189ba8 <arm_cfft_f32+0x250>
34189b78:	e79c      	b.n	34189ab4 <arm_cfft_f32+0x15c>
34189b7a:	ed9f aa0c 	vldr	s20, [pc, #48]	@ 34189bac <arm_cfft_f32+0x254>
34189b7e:	6840      	ldr	r0, [r0, #4]
34189b80:	e7be      	b.n	34189b00 <arm_cfft_f32+0x1a8>
34189b82:	ed9f aa0b 	vldr	s20, [pc, #44]	@ 34189bb0 <arm_cfft_f32+0x258>
34189b86:	6840      	ldr	r0, [r0, #4]
34189b88:	e7ba      	b.n	34189b00 <arm_cfft_f32+0x1a8>
34189b8a:	ed9f 0a0a 	vldr	s0, [pc, #40]	@ 34189bb4 <arm_cfft_f32+0x25c>
34189b8e:	e791      	b.n	34189ab4 <arm_cfft_f32+0x15c>
34189b90:	ed9f 0a09 	vldr	s0, [pc, #36]	@ 34189bb8 <arm_cfft_f32+0x260>
34189b94:	e78e      	b.n	34189ab4 <arm_cfft_f32+0x15c>
34189b96:	ed9f 0a09 	vldr	s0, [pc, #36]	@ 34189bbc <arm_cfft_f32+0x264>
34189b9a:	e78b      	b.n	34189ab4 <arm_cfft_f32+0x15c>
34189b9c:	3a800000 	.word	0x3a800000
34189ba0:	3d000000 	.word	0x3d000000
34189ba4:	3c000000 	.word	0x3c000000
34189ba8:	39800000 	.word	0x39800000
34189bac:	3b000000 	.word	0x3b000000
34189bb0:	3a000000 	.word	0x3a000000
34189bb4:	3b800000 	.word	0x3b800000
34189bb8:	3d800000 	.word	0x3d800000
34189bbc:	3c800000 	.word	0x3c800000

34189bc0 <arm_cfft_init_512_f16>:
34189bc0:	b530      	push	{r4, r5, lr}
34189bc2:	4910      	ldr	r1, [pc, #64]	@ (34189c04 <arm_cfft_init_512_f16+0x44>)
34189bc4:	4c10      	ldr	r4, [pc, #64]	@ (34189c08 <arm_cfft_init_512_f16+0x48>)
34189bc6:	4a11      	ldr	r2, [pc, #68]	@ (34189c0c <arm_cfft_init_512_f16+0x4c>)
34189bc8:	4b11      	ldr	r3, [pc, #68]	@ (34189c10 <arm_cfft_init_512_f16+0x50>)
34189bca:	b085      	sub	sp, #20
34189bcc:	e9cd 4100 	strd	r4, r1, [sp]
34189bd0:	e9cd 2302 	strd	r2, r3, [sp, #8]
34189bd4:	f44f 7e00 	mov.w	lr, #512	@ 0x200
34189bd8:	4603      	mov	r3, r0
34189bda:	ed9d 7f00 	vldrw.u32	q3, [sp, #0]
34189bde:	f44f 7cf0 	mov.w	ip, #480	@ 0x1e0
34189be2:	2000      	movs	r0, #0
34189be4:	490b      	ldr	r1, [pc, #44]	@ (34189c14 <arm_cfft_init_512_f16+0x54>)
34189be6:	4d0c      	ldr	r5, [pc, #48]	@ (34189c18 <arm_cfft_init_512_f16+0x58>)
34189be8:	4c0c      	ldr	r4, [pc, #48]	@ (34189c1c <arm_cfft_init_512_f16+0x5c>)
34189bea:	4a0d      	ldr	r2, [pc, #52]	@ (34189c20 <arm_cfft_init_512_f16+0x60>)
34189bec:	ed83 7f04 	vstrw.32	q3, [r3, #16]
34189bf0:	f8a3 e000 	strh.w	lr, [r3]
34189bf4:	f8a3 c00c 	strh.w	ip, [r3, #12]
34189bf8:	6099      	str	r1, [r3, #8]
34189bfa:	605d      	str	r5, [r3, #4]
34189bfc:	621c      	str	r4, [r3, #32]
34189bfe:	625a      	str	r2, [r3, #36]	@ 0x24
34189c00:	b005      	add	sp, #20
34189c02:	bd30      	pop	{r4, r5, pc}
34189c04:	3418ef60 	.word	0x3418ef60
34189c08:	3418ef70 	.word	0x3418ef70
34189c0c:	3418ef50 	.word	0x3418ef50
34189c10:	3418ee00 	.word	0x3418ee00
34189c14:	3418c790 	.word	0x3418c790
34189c18:	3418db50 	.word	0x3418db50
34189c1c:	3418ecb0 	.word	0x3418ecb0
34189c20:	3418eb60 	.word	0x3418eb60

34189c24 <arm_cfft_init_512_f32>:
34189c24:	b530      	push	{r4, r5, lr}
34189c26:	4910      	ldr	r1, [pc, #64]	@ (34189c68 <arm_cfft_init_512_f32+0x44>)
34189c28:	4c10      	ldr	r4, [pc, #64]	@ (34189c6c <arm_cfft_init_512_f32+0x48>)
34189c2a:	4a11      	ldr	r2, [pc, #68]	@ (34189c70 <arm_cfft_init_512_f32+0x4c>)
34189c2c:	4b11      	ldr	r3, [pc, #68]	@ (34189c74 <arm_cfft_init_512_f32+0x50>)
34189c2e:	b085      	sub	sp, #20
34189c30:	e9cd 4100 	strd	r4, r1, [sp]
34189c34:	e9cd 2302 	strd	r2, r3, [sp, #8]
34189c38:	f44f 7e00 	mov.w	lr, #512	@ 0x200
34189c3c:	4603      	mov	r3, r0
34189c3e:	ed9d 7f00 	vldrw.u32	q3, [sp, #0]
34189c42:	f44f 7cf0 	mov.w	ip, #480	@ 0x1e0
34189c46:	2000      	movs	r0, #0
34189c48:	490b      	ldr	r1, [pc, #44]	@ (34189c78 <arm_cfft_init_512_f32+0x54>)
34189c4a:	4d0c      	ldr	r5, [pc, #48]	@ (34189c7c <arm_cfft_init_512_f32+0x58>)
34189c4c:	4c0c      	ldr	r4, [pc, #48]	@ (34189c80 <arm_cfft_init_512_f32+0x5c>)
34189c4e:	4a0d      	ldr	r2, [pc, #52]	@ (34189c84 <arm_cfft_init_512_f32+0x60>)
34189c50:	ed83 7f04 	vstrw.32	q3, [r3, #16]
34189c54:	f8a3 e000 	strh.w	lr, [r3]
34189c58:	f8a3 c00c 	strh.w	ip, [r3, #12]
34189c5c:	6099      	str	r1, [r3, #8]
34189c5e:	605d      	str	r5, [r3, #4]
34189c60:	621c      	str	r4, [r3, #32]
34189c62:	625a      	str	r2, [r3, #36]	@ 0x24
34189c64:	b005      	add	sp, #20
34189c66:	bd30      	pop	{r4, r5, pc}
34189c68:	3418eb40 	.word	0x3418eb40
34189c6c:	3418eb50 	.word	0x3418eb50
34189c70:	3418eb30 	.word	0x3418eb30
34189c74:	3418e890 	.word	0x3418e890
34189c78:	3418c790 	.word	0x3418c790
34189c7c:	3418cb50 	.word	0x3418cb50
34189c80:	3418e5f0 	.word	0x3418e5f0
34189c84:	3418e350 	.word	0x3418e350

34189c88 <__cvt>:
34189c88:	b5f0      	push	{r4, r5, r6, r7, lr}
34189c8a:	ed2d 8b02 	vpush	{d8}
34189c8e:	eeb0 8b40 	vmov.f64	d8, d0
34189c92:	b085      	sub	sp, #20
34189c94:	4617      	mov	r7, r2
34189c96:	460c      	mov	r4, r1
34189c98:	9d0d      	ldr	r5, [sp, #52]	@ 0x34
34189c9a:	ee18 2a90 	vmov	r2, s17
34189c9e:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
34189ca0:	f025 0520 	bic.w	r5, r5, #32
34189ca4:	2a00      	cmp	r2, #0
34189ca6:	bfb6      	itet	lt
34189ca8:	222d      	movlt	r2, #45	@ 0x2d
34189caa:	2200      	movge	r2, #0
34189cac:	eeb1 8b40 	vneglt.f64	d8, d0
34189cb0:	2d46      	cmp	r5, #70	@ 0x46
34189cb2:	701a      	strb	r2, [r3, #0]
34189cb4:	d004      	beq.n	34189cc0 <__cvt+0x38>
34189cb6:	2d45      	cmp	r5, #69	@ 0x45
34189cb8:	d100      	bne.n	34189cbc <__cvt+0x34>
34189cba:	3401      	adds	r4, #1
34189cbc:	2102      	movs	r1, #2
34189cbe:	e000      	b.n	34189cc2 <__cvt+0x3a>
34189cc0:	2103      	movs	r1, #3
34189cc2:	ab03      	add	r3, sp, #12
34189cc4:	eeb0 0b48 	vmov.f64	d0, d8
34189cc8:	4622      	mov	r2, r4
34189cca:	9301      	str	r3, [sp, #4]
34189ccc:	ab02      	add	r3, sp, #8
34189cce:	9300      	str	r3, [sp, #0]
34189cd0:	4633      	mov	r3, r6
34189cd2:	f000 ff4d 	bl	3418ab70 <_dtoa_r>
34189cd6:	2d47      	cmp	r5, #71	@ 0x47
34189cd8:	d114      	bne.n	34189d04 <__cvt+0x7c>
34189cda:	07fb      	lsls	r3, r7, #31
34189cdc:	d50a      	bpl.n	34189cf4 <__cvt+0x6c>
34189cde:	1902      	adds	r2, r0, r4
34189ce0:	eeb5 8b40 	vcmp.f64	d8, #0.0
34189ce4:	2130      	movs	r1, #48	@ 0x30
34189ce6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189cea:	bf08      	it	eq
34189cec:	9203      	streq	r2, [sp, #12]
34189cee:	9b03      	ldr	r3, [sp, #12]
34189cf0:	4293      	cmp	r3, r2
34189cf2:	d319      	bcc.n	34189d28 <__cvt+0xa0>
34189cf4:	9b03      	ldr	r3, [sp, #12]
34189cf6:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34189cf8:	1a1b      	subs	r3, r3, r0
34189cfa:	6013      	str	r3, [r2, #0]
34189cfc:	b005      	add	sp, #20
34189cfe:	ecbd 8b02 	vpop	{d8}
34189d02:	bdf0      	pop	{r4, r5, r6, r7, pc}
34189d04:	2d46      	cmp	r5, #70	@ 0x46
34189d06:	eb00 0204 	add.w	r2, r0, r4
34189d0a:	d1e9      	bne.n	34189ce0 <__cvt+0x58>
34189d0c:	7803      	ldrb	r3, [r0, #0]
34189d0e:	2b30      	cmp	r3, #48	@ 0x30
34189d10:	d107      	bne.n	34189d22 <__cvt+0x9a>
34189d12:	eeb5 8b40 	vcmp.f64	d8, #0.0
34189d16:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189d1a:	bf1c      	itt	ne
34189d1c:	f1c4 0401 	rsbne	r4, r4, #1
34189d20:	6034      	strne	r4, [r6, #0]
34189d22:	6833      	ldr	r3, [r6, #0]
34189d24:	441a      	add	r2, r3
34189d26:	e7db      	b.n	34189ce0 <__cvt+0x58>
34189d28:	1c5c      	adds	r4, r3, #1
34189d2a:	9403      	str	r4, [sp, #12]
34189d2c:	7019      	strb	r1, [r3, #0]
34189d2e:	e7de      	b.n	34189cee <__cvt+0x66>

34189d30 <__exponent>:
34189d30:	b5f7      	push	{r0, r1, r2, r4, r5, r6, r7, lr}
34189d32:	2900      	cmp	r1, #0
34189d34:	7002      	strb	r2, [r0, #0]
34189d36:	bfba      	itte	lt
34189d38:	4249      	neglt	r1, r1
34189d3a:	232d      	movlt	r3, #45	@ 0x2d
34189d3c:	232b      	movge	r3, #43	@ 0x2b
34189d3e:	2909      	cmp	r1, #9
34189d40:	7043      	strb	r3, [r0, #1]
34189d42:	dd28      	ble.n	34189d96 <__exponent+0x66>
34189d44:	f10d 0407 	add.w	r4, sp, #7
34189d48:	270a      	movs	r7, #10
34189d4a:	4625      	mov	r5, r4
34189d4c:	4622      	mov	r2, r4
34189d4e:	3c01      	subs	r4, #1
34189d50:	fbb1 f6f7 	udiv	r6, r1, r7
34189d54:	fb07 1316 	mls	r3, r7, r6, r1
34189d58:	3330      	adds	r3, #48	@ 0x30
34189d5a:	f802 3c01 	strb.w	r3, [r2, #-1]
34189d5e:	460b      	mov	r3, r1
34189d60:	4631      	mov	r1, r6
34189d62:	2b63      	cmp	r3, #99	@ 0x63
34189d64:	dcf2      	bgt.n	34189d4c <__exponent+0x1c>
34189d66:	3130      	adds	r1, #48	@ 0x30
34189d68:	1e93      	subs	r3, r2, #2
34189d6a:	f804 1c01 	strb.w	r1, [r4, #-1]
34189d6e:	1c41      	adds	r1, r0, #1
34189d70:	461c      	mov	r4, r3
34189d72:	42ab      	cmp	r3, r5
34189d74:	d30a      	bcc.n	34189d8c <__exponent+0x5c>
34189d76:	f10d 0309 	add.w	r3, sp, #9
34189d7a:	1a9b      	subs	r3, r3, r2
34189d7c:	1c82      	adds	r2, r0, #2
34189d7e:	42a5      	cmp	r5, r4
34189d80:	bf38      	it	cc
34189d82:	2300      	movcc	r3, #0
34189d84:	4413      	add	r3, r2
34189d86:	1a18      	subs	r0, r3, r0
34189d88:	b003      	add	sp, #12
34189d8a:	bdf0      	pop	{r4, r5, r6, r7, pc}
34189d8c:	f813 6b01 	ldrb.w	r6, [r3], #1
34189d90:	f801 6f01 	strb.w	r6, [r1, #1]!
34189d94:	e7ed      	b.n	34189d72 <__exponent+0x42>
34189d96:	2330      	movs	r3, #48	@ 0x30
34189d98:	3130      	adds	r1, #48	@ 0x30
34189d9a:	7083      	strb	r3, [r0, #2]
34189d9c:	1d03      	adds	r3, r0, #4
34189d9e:	70c1      	strb	r1, [r0, #3]
34189da0:	e7f1      	b.n	34189d86 <__exponent+0x56>
34189da2:	0000      	movs	r0, r0
34189da4:	0000      	movs	r0, r0
	...

34189da8 <_printf_float>:
34189da8:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189dac:	b08d      	sub	sp, #52	@ 0x34
34189dae:	460c      	mov	r4, r1
34189db0:	4616      	mov	r6, r2
34189db2:	461f      	mov	r7, r3
34189db4:	f8dd 8058 	ldr.w	r8, [sp, #88]	@ 0x58
34189db8:	4605      	mov	r5, r0
34189dba:	f000 fdb9 	bl	3418a930 <_localeconv_r>
34189dbe:	f8d0 b000 	ldr.w	fp, [r0]
34189dc2:	4658      	mov	r0, fp
34189dc4:	f7f6 fea4 	bl	34180b10 <strlen>
34189dc8:	2300      	movs	r3, #0
34189dca:	f894 9018 	ldrb.w	r9, [r4, #24]
34189dce:	930a      	str	r3, [sp, #40]	@ 0x28
34189dd0:	f8d8 3000 	ldr.w	r3, [r8]
34189dd4:	6822      	ldr	r2, [r4, #0]
34189dd6:	3307      	adds	r3, #7
34189dd8:	9005      	str	r0, [sp, #20]
34189dda:	f023 0307 	bic.w	r3, r3, #7
34189dde:	ecb3 0b02 	vldmia	r3!, {d0}
34189de2:	ed9f 7b99 	vldr	d7, [pc, #612]	@ 3418a048 <_printf_float+0x2a0>
34189de6:	eeb0 6bc0 	vabs.f64	d6, d0
34189dea:	f8c8 3000 	str.w	r3, [r8]
34189dee:	ed84 0b12 	vstr	d0, [r4, #72]	@ 0x48
34189df2:	eeb4 6b47 	vcmp.f64	d6, d7
34189df6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189dfa:	dd24      	ble.n	34189e46 <_printf_float+0x9e>
34189dfc:	eeb5 0bc0 	vcmpe.f64	d0, #0.0
34189e00:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189e04:	d502      	bpl.n	34189e0c <_printf_float+0x64>
34189e06:	232d      	movs	r3, #45	@ 0x2d
34189e08:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189e0c:	4990      	ldr	r1, [pc, #576]	@ (3418a050 <_printf_float+0x2a8>)
34189e0e:	4b91      	ldr	r3, [pc, #580]	@ (3418a054 <_printf_float+0x2ac>)
34189e10:	f1b9 0f47 	cmp.w	r9, #71	@ 0x47
34189e14:	bf8c      	ite	hi
34189e16:	4688      	movhi	r8, r1
34189e18:	4698      	movls	r8, r3
34189e1a:	f022 0204 	bic.w	r2, r2, #4
34189e1e:	2303      	movs	r3, #3
34189e20:	f04f 0a00 	mov.w	sl, #0
34189e24:	6022      	str	r2, [r4, #0]
34189e26:	6123      	str	r3, [r4, #16]
34189e28:	4633      	mov	r3, r6
34189e2a:	aa0b      	add	r2, sp, #44	@ 0x2c
34189e2c:	4621      	mov	r1, r4
34189e2e:	4628      	mov	r0, r5
34189e30:	9700      	str	r7, [sp, #0]
34189e32:	f000 f9d3 	bl	3418a1dc <_printf_common>
34189e36:	3001      	adds	r0, #1
34189e38:	f040 8089 	bne.w	34189f4e <_printf_float+0x1a6>
34189e3c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189e40:	b00d      	add	sp, #52	@ 0x34
34189e42:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34189e46:	eeb4 0b40 	vcmp.f64	d0, d0
34189e4a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189e4e:	d709      	bvc.n	34189e64 <_printf_float+0xbc>
34189e50:	ee10 3a90 	vmov	r3, s1
34189e54:	4980      	ldr	r1, [pc, #512]	@ (3418a058 <_printf_float+0x2b0>)
34189e56:	2b00      	cmp	r3, #0
34189e58:	bfbc      	itt	lt
34189e5a:	232d      	movlt	r3, #45	@ 0x2d
34189e5c:	f884 3043 	strblt.w	r3, [r4, #67]	@ 0x43
34189e60:	4b7e      	ldr	r3, [pc, #504]	@ (3418a05c <_printf_float+0x2b4>)
34189e62:	e7d5      	b.n	34189e10 <_printf_float+0x68>
34189e64:	6863      	ldr	r3, [r4, #4]
34189e66:	f009 0adf 	and.w	sl, r9, #223	@ 0xdf
34189e6a:	1c59      	adds	r1, r3, #1
34189e6c:	d139      	bne.n	34189ee2 <_printf_float+0x13a>
34189e6e:	2306      	movs	r3, #6
34189e70:	6063      	str	r3, [r4, #4]
34189e72:	f442 6280 	orr.w	r2, r2, #1024	@ 0x400
34189e76:	2300      	movs	r3, #0
34189e78:	4628      	mov	r0, r5
34189e7a:	6022      	str	r2, [r4, #0]
34189e7c:	9303      	str	r3, [sp, #12]
34189e7e:	ab0a      	add	r3, sp, #40	@ 0x28
34189e80:	e9cd 9301 	strd	r9, r3, [sp, #4]
34189e84:	ab09      	add	r3, sp, #36	@ 0x24
34189e86:	9300      	str	r3, [sp, #0]
34189e88:	f10d 0323 	add.w	r3, sp, #35	@ 0x23
34189e8c:	6861      	ldr	r1, [r4, #4]
34189e8e:	f7ff fefb 	bl	34189c88 <__cvt>
34189e92:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
34189e96:	4680      	mov	r8, r0
34189e98:	9909      	ldr	r1, [sp, #36]	@ 0x24
34189e9a:	d129      	bne.n	34189ef0 <_printf_float+0x148>
34189e9c:	1cc8      	adds	r0, r1, #3
34189e9e:	db02      	blt.n	34189ea6 <_printf_float+0xfe>
34189ea0:	6863      	ldr	r3, [r4, #4]
34189ea2:	428b      	cmp	r3, r1
34189ea4:	da41      	bge.n	34189f2a <_printf_float+0x182>
34189ea6:	f1a9 0902 	sub.w	r9, r9, #2
34189eaa:	fa5f f989 	uxtb.w	r9, r9
34189eae:	3901      	subs	r1, #1
34189eb0:	464a      	mov	r2, r9
34189eb2:	f104 0050 	add.w	r0, r4, #80	@ 0x50
34189eb6:	9109      	str	r1, [sp, #36]	@ 0x24
34189eb8:	f7ff ff3a 	bl	34189d30 <__exponent>
34189ebc:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
34189ebe:	4682      	mov	sl, r0
34189ec0:	1813      	adds	r3, r2, r0
34189ec2:	2a01      	cmp	r2, #1
34189ec4:	6123      	str	r3, [r4, #16]
34189ec6:	dc02      	bgt.n	34189ece <_printf_float+0x126>
34189ec8:	6822      	ldr	r2, [r4, #0]
34189eca:	07d2      	lsls	r2, r2, #31
34189ecc:	d501      	bpl.n	34189ed2 <_printf_float+0x12a>
34189ece:	3301      	adds	r3, #1
34189ed0:	6123      	str	r3, [r4, #16]
34189ed2:	f89d 3023 	ldrb.w	r3, [sp, #35]	@ 0x23
34189ed6:	2b00      	cmp	r3, #0
34189ed8:	d0a6      	beq.n	34189e28 <_printf_float+0x80>
34189eda:	232d      	movs	r3, #45	@ 0x2d
34189edc:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189ee0:	e7a2      	b.n	34189e28 <_printf_float+0x80>
34189ee2:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
34189ee6:	d1c4      	bne.n	34189e72 <_printf_float+0xca>
34189ee8:	2b00      	cmp	r3, #0
34189eea:	d1c2      	bne.n	34189e72 <_printf_float+0xca>
34189eec:	2301      	movs	r3, #1
34189eee:	e7bf      	b.n	34189e70 <_printf_float+0xc8>
34189ef0:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
34189ef4:	d9db      	bls.n	34189eae <_printf_float+0x106>
34189ef6:	f1b9 0f66 	cmp.w	r9, #102	@ 0x66
34189efa:	d118      	bne.n	34189f2e <_printf_float+0x186>
34189efc:	2900      	cmp	r1, #0
34189efe:	6863      	ldr	r3, [r4, #4]
34189f00:	dd0b      	ble.n	34189f1a <_printf_float+0x172>
34189f02:	6121      	str	r1, [r4, #16]
34189f04:	b913      	cbnz	r3, 34189f0c <_printf_float+0x164>
34189f06:	6822      	ldr	r2, [r4, #0]
34189f08:	07d0      	lsls	r0, r2, #31
34189f0a:	d502      	bpl.n	34189f12 <_printf_float+0x16a>
34189f0c:	3301      	adds	r3, #1
34189f0e:	440b      	add	r3, r1
34189f10:	6123      	str	r3, [r4, #16]
34189f12:	f04f 0a00 	mov.w	sl, #0
34189f16:	65a1      	str	r1, [r4, #88]	@ 0x58
34189f18:	e7db      	b.n	34189ed2 <_printf_float+0x12a>
34189f1a:	b913      	cbnz	r3, 34189f22 <_printf_float+0x17a>
34189f1c:	6822      	ldr	r2, [r4, #0]
34189f1e:	07d2      	lsls	r2, r2, #31
34189f20:	d501      	bpl.n	34189f26 <_printf_float+0x17e>
34189f22:	3302      	adds	r3, #2
34189f24:	e7f4      	b.n	34189f10 <_printf_float+0x168>
34189f26:	2301      	movs	r3, #1
34189f28:	e7f2      	b.n	34189f10 <_printf_float+0x168>
34189f2a:	f04f 0967 	mov.w	r9, #103	@ 0x67
34189f2e:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34189f30:	428b      	cmp	r3, r1
34189f32:	dc05      	bgt.n	34189f40 <_printf_float+0x198>
34189f34:	6823      	ldr	r3, [r4, #0]
34189f36:	6121      	str	r1, [r4, #16]
34189f38:	07d8      	lsls	r0, r3, #31
34189f3a:	d5ea      	bpl.n	34189f12 <_printf_float+0x16a>
34189f3c:	1c4b      	adds	r3, r1, #1
34189f3e:	e7e7      	b.n	34189f10 <_printf_float+0x168>
34189f40:	2900      	cmp	r1, #0
34189f42:	bfd4      	ite	le
34189f44:	f1c1 0202 	rsble	r2, r1, #2
34189f48:	2201      	movgt	r2, #1
34189f4a:	4413      	add	r3, r2
34189f4c:	e7e0      	b.n	34189f10 <_printf_float+0x168>
34189f4e:	6823      	ldr	r3, [r4, #0]
34189f50:	055a      	lsls	r2, r3, #21
34189f52:	d407      	bmi.n	34189f64 <_printf_float+0x1bc>
34189f54:	6923      	ldr	r3, [r4, #16]
34189f56:	4642      	mov	r2, r8
34189f58:	4631      	mov	r1, r6
34189f5a:	4628      	mov	r0, r5
34189f5c:	47b8      	blx	r7
34189f5e:	3001      	adds	r0, #1
34189f60:	d12a      	bne.n	34189fb8 <_printf_float+0x210>
34189f62:	e76b      	b.n	34189e3c <_printf_float+0x94>
34189f64:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
34189f68:	f240 80e2 	bls.w	3418a130 <_printf_float+0x388>
34189f6c:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
34189f70:	eeb5 7b40 	vcmp.f64	d7, #0.0
34189f74:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189f78:	d133      	bne.n	34189fe2 <_printf_float+0x23a>
34189f7a:	2301      	movs	r3, #1
34189f7c:	4a38      	ldr	r2, [pc, #224]	@ (3418a060 <_printf_float+0x2b8>)
34189f7e:	4631      	mov	r1, r6
34189f80:	4628      	mov	r0, r5
34189f82:	47b8      	blx	r7
34189f84:	3001      	adds	r0, #1
34189f86:	f43f af59 	beq.w	34189e3c <_printf_float+0x94>
34189f8a:	e9dd 3809 	ldrd	r3, r8, [sp, #36]	@ 0x24
34189f8e:	4543      	cmp	r3, r8
34189f90:	db02      	blt.n	34189f98 <_printf_float+0x1f0>
34189f92:	6823      	ldr	r3, [r4, #0]
34189f94:	07d8      	lsls	r0, r3, #31
34189f96:	d50f      	bpl.n	34189fb8 <_printf_float+0x210>
34189f98:	9b05      	ldr	r3, [sp, #20]
34189f9a:	465a      	mov	r2, fp
34189f9c:	4631      	mov	r1, r6
34189f9e:	4628      	mov	r0, r5
34189fa0:	47b8      	blx	r7
34189fa2:	3001      	adds	r0, #1
34189fa4:	f43f af4a 	beq.w	34189e3c <_printf_float+0x94>
34189fa8:	f04f 0900 	mov.w	r9, #0
34189fac:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
34189fb0:	f104 0a1a 	add.w	sl, r4, #26
34189fb4:	45c8      	cmp	r8, r9
34189fb6:	dc09      	bgt.n	34189fcc <_printf_float+0x224>
34189fb8:	6823      	ldr	r3, [r4, #0]
34189fba:	079b      	lsls	r3, r3, #30
34189fbc:	f100 8109 	bmi.w	3418a1d2 <_printf_float+0x42a>
34189fc0:	68e0      	ldr	r0, [r4, #12]
34189fc2:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34189fc4:	4298      	cmp	r0, r3
34189fc6:	bfb8      	it	lt
34189fc8:	4618      	movlt	r0, r3
34189fca:	e739      	b.n	34189e40 <_printf_float+0x98>
34189fcc:	2301      	movs	r3, #1
34189fce:	4652      	mov	r2, sl
34189fd0:	4631      	mov	r1, r6
34189fd2:	4628      	mov	r0, r5
34189fd4:	47b8      	blx	r7
34189fd6:	3001      	adds	r0, #1
34189fd8:	f43f af30 	beq.w	34189e3c <_printf_float+0x94>
34189fdc:	f109 0901 	add.w	r9, r9, #1
34189fe0:	e7e8      	b.n	34189fb4 <_printf_float+0x20c>
34189fe2:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189fe4:	2b00      	cmp	r3, #0
34189fe6:	dc3d      	bgt.n	3418a064 <_printf_float+0x2bc>
34189fe8:	2301      	movs	r3, #1
34189fea:	4a1d      	ldr	r2, [pc, #116]	@ (3418a060 <_printf_float+0x2b8>)
34189fec:	4631      	mov	r1, r6
34189fee:	4628      	mov	r0, r5
34189ff0:	47b8      	blx	r7
34189ff2:	3001      	adds	r0, #1
34189ff4:	f43f af22 	beq.w	34189e3c <_printf_float+0x94>
34189ff8:	e9dd 3909 	ldrd	r3, r9, [sp, #36]	@ 0x24
34189ffc:	ea59 0303 	orrs.w	r3, r9, r3
3418a000:	d102      	bne.n	3418a008 <_printf_float+0x260>
3418a002:	6823      	ldr	r3, [r4, #0]
3418a004:	07d9      	lsls	r1, r3, #31
3418a006:	d5d7      	bpl.n	34189fb8 <_printf_float+0x210>
3418a008:	9b05      	ldr	r3, [sp, #20]
3418a00a:	465a      	mov	r2, fp
3418a00c:	4631      	mov	r1, r6
3418a00e:	4628      	mov	r0, r5
3418a010:	47b8      	blx	r7
3418a012:	3001      	adds	r0, #1
3418a014:	f43f af12 	beq.w	34189e3c <_printf_float+0x94>
3418a018:	f04f 0a00 	mov.w	sl, #0
3418a01c:	f104 0b1a 	add.w	fp, r4, #26
3418a020:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418a022:	425b      	negs	r3, r3
3418a024:	4553      	cmp	r3, sl
3418a026:	dc01      	bgt.n	3418a02c <_printf_float+0x284>
3418a028:	464b      	mov	r3, r9
3418a02a:	e794      	b.n	34189f56 <_printf_float+0x1ae>
3418a02c:	2301      	movs	r3, #1
3418a02e:	465a      	mov	r2, fp
3418a030:	4631      	mov	r1, r6
3418a032:	4628      	mov	r0, r5
3418a034:	47b8      	blx	r7
3418a036:	3001      	adds	r0, #1
3418a038:	f43f af00 	beq.w	34189e3c <_printf_float+0x94>
3418a03c:	f10a 0a01 	add.w	sl, sl, #1
3418a040:	e7ee      	b.n	3418a020 <_printf_float+0x278>
3418a042:	bf00      	nop
3418a044:	f3af 8000 	nop.w
3418a048:	ffffffff 	.word	0xffffffff
3418a04c:	7fefffff 	.word	0x7fefffff
3418a050:	3418ef84 	.word	0x3418ef84
3418a054:	3418ef80 	.word	0x3418ef80
3418a058:	3418ef8c 	.word	0x3418ef8c
3418a05c:	3418ef88 	.word	0x3418ef88
3418a060:	3418ef90 	.word	0x3418ef90
3418a064:	6da3      	ldr	r3, [r4, #88]	@ 0x58
3418a066:	f8dd a028 	ldr.w	sl, [sp, #40]	@ 0x28
3418a06a:	4553      	cmp	r3, sl
3418a06c:	bfa8      	it	ge
3418a06e:	4653      	movge	r3, sl
3418a070:	2b00      	cmp	r3, #0
3418a072:	4699      	mov	r9, r3
3418a074:	dc37      	bgt.n	3418a0e6 <_printf_float+0x33e>
3418a076:	2300      	movs	r3, #0
3418a078:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
3418a07c:	f104 021a 	add.w	r2, r4, #26
3418a080:	9307      	str	r3, [sp, #28]
3418a082:	6da3      	ldr	r3, [r4, #88]	@ 0x58
3418a084:	9907      	ldr	r1, [sp, #28]
3418a086:	9306      	str	r3, [sp, #24]
3418a088:	eba3 0309 	sub.w	r3, r3, r9
3418a08c:	428b      	cmp	r3, r1
3418a08e:	dc31      	bgt.n	3418a0f4 <_printf_float+0x34c>
3418a090:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418a092:	459a      	cmp	sl, r3
3418a094:	dc3b      	bgt.n	3418a10e <_printf_float+0x366>
3418a096:	6823      	ldr	r3, [r4, #0]
3418a098:	07da      	lsls	r2, r3, #31
3418a09a:	d438      	bmi.n	3418a10e <_printf_float+0x366>
3418a09c:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418a09e:	ebaa 0903 	sub.w	r9, sl, r3
3418a0a2:	9b06      	ldr	r3, [sp, #24]
3418a0a4:	ebaa 0303 	sub.w	r3, sl, r3
3418a0a8:	4599      	cmp	r9, r3
3418a0aa:	bfa8      	it	ge
3418a0ac:	4699      	movge	r9, r3
3418a0ae:	f1b9 0f00 	cmp.w	r9, #0
3418a0b2:	dc34      	bgt.n	3418a11e <_printf_float+0x376>
3418a0b4:	f04f 0800 	mov.w	r8, #0
3418a0b8:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
3418a0bc:	f104 0b1a 	add.w	fp, r4, #26
3418a0c0:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418a0c2:	ebaa 0303 	sub.w	r3, sl, r3
3418a0c6:	eba3 0309 	sub.w	r3, r3, r9
3418a0ca:	4543      	cmp	r3, r8
3418a0cc:	f77f af74 	ble.w	34189fb8 <_printf_float+0x210>
3418a0d0:	2301      	movs	r3, #1
3418a0d2:	465a      	mov	r2, fp
3418a0d4:	4631      	mov	r1, r6
3418a0d6:	4628      	mov	r0, r5
3418a0d8:	47b8      	blx	r7
3418a0da:	3001      	adds	r0, #1
3418a0dc:	f43f aeae 	beq.w	34189e3c <_printf_float+0x94>
3418a0e0:	f108 0801 	add.w	r8, r8, #1
3418a0e4:	e7ec      	b.n	3418a0c0 <_printf_float+0x318>
3418a0e6:	4642      	mov	r2, r8
3418a0e8:	4631      	mov	r1, r6
3418a0ea:	4628      	mov	r0, r5
3418a0ec:	47b8      	blx	r7
3418a0ee:	3001      	adds	r0, #1
3418a0f0:	d1c1      	bne.n	3418a076 <_printf_float+0x2ce>
3418a0f2:	e6a3      	b.n	34189e3c <_printf_float+0x94>
3418a0f4:	2301      	movs	r3, #1
3418a0f6:	4631      	mov	r1, r6
3418a0f8:	4628      	mov	r0, r5
3418a0fa:	9206      	str	r2, [sp, #24]
3418a0fc:	47b8      	blx	r7
3418a0fe:	3001      	adds	r0, #1
3418a100:	f43f ae9c 	beq.w	34189e3c <_printf_float+0x94>
3418a104:	9b07      	ldr	r3, [sp, #28]
3418a106:	9a06      	ldr	r2, [sp, #24]
3418a108:	3301      	adds	r3, #1
3418a10a:	9307      	str	r3, [sp, #28]
3418a10c:	e7b9      	b.n	3418a082 <_printf_float+0x2da>
3418a10e:	9b05      	ldr	r3, [sp, #20]
3418a110:	465a      	mov	r2, fp
3418a112:	4631      	mov	r1, r6
3418a114:	4628      	mov	r0, r5
3418a116:	47b8      	blx	r7
3418a118:	3001      	adds	r0, #1
3418a11a:	d1bf      	bne.n	3418a09c <_printf_float+0x2f4>
3418a11c:	e68e      	b.n	34189e3c <_printf_float+0x94>
3418a11e:	9a06      	ldr	r2, [sp, #24]
3418a120:	464b      	mov	r3, r9
3418a122:	4631      	mov	r1, r6
3418a124:	4628      	mov	r0, r5
3418a126:	4442      	add	r2, r8
3418a128:	47b8      	blx	r7
3418a12a:	3001      	adds	r0, #1
3418a12c:	d1c2      	bne.n	3418a0b4 <_printf_float+0x30c>
3418a12e:	e685      	b.n	34189e3c <_printf_float+0x94>
3418a130:	f8dd 9028 	ldr.w	r9, [sp, #40]	@ 0x28
3418a134:	f1b9 0f01 	cmp.w	r9, #1
3418a138:	dc01      	bgt.n	3418a13e <_printf_float+0x396>
3418a13a:	07db      	lsls	r3, r3, #31
3418a13c:	d536      	bpl.n	3418a1ac <_printf_float+0x404>
3418a13e:	2301      	movs	r3, #1
3418a140:	4642      	mov	r2, r8
3418a142:	4631      	mov	r1, r6
3418a144:	4628      	mov	r0, r5
3418a146:	47b8      	blx	r7
3418a148:	3001      	adds	r0, #1
3418a14a:	f43f ae77 	beq.w	34189e3c <_printf_float+0x94>
3418a14e:	9b05      	ldr	r3, [sp, #20]
3418a150:	465a      	mov	r2, fp
3418a152:	4631      	mov	r1, r6
3418a154:	4628      	mov	r0, r5
3418a156:	47b8      	blx	r7
3418a158:	3001      	adds	r0, #1
3418a15a:	f43f ae6f 	beq.w	34189e3c <_printf_float+0x94>
3418a15e:	f109 39ff 	add.w	r9, r9, #4294967295	@ 0xffffffff
3418a162:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
3418a166:	eeb5 7b40 	vcmp.f64	d7, #0.0
3418a16a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a16e:	d018      	beq.n	3418a1a2 <_printf_float+0x3fa>
3418a170:	464b      	mov	r3, r9
3418a172:	f108 0201 	add.w	r2, r8, #1
3418a176:	4631      	mov	r1, r6
3418a178:	4628      	mov	r0, r5
3418a17a:	47b8      	blx	r7
3418a17c:	3001      	adds	r0, #1
3418a17e:	d10c      	bne.n	3418a19a <_printf_float+0x3f2>
3418a180:	e65c      	b.n	34189e3c <_printf_float+0x94>
3418a182:	2301      	movs	r3, #1
3418a184:	465a      	mov	r2, fp
3418a186:	4631      	mov	r1, r6
3418a188:	4628      	mov	r0, r5
3418a18a:	47b8      	blx	r7
3418a18c:	3001      	adds	r0, #1
3418a18e:	f43f ae55 	beq.w	34189e3c <_printf_float+0x94>
3418a192:	f108 0801 	add.w	r8, r8, #1
3418a196:	45c8      	cmp	r8, r9
3418a198:	dbf3      	blt.n	3418a182 <_printf_float+0x3da>
3418a19a:	4653      	mov	r3, sl
3418a19c:	f104 0250 	add.w	r2, r4, #80	@ 0x50
3418a1a0:	e6da      	b.n	34189f58 <_printf_float+0x1b0>
3418a1a2:	f04f 0800 	mov.w	r8, #0
3418a1a6:	f104 0b1a 	add.w	fp, r4, #26
3418a1aa:	e7f4      	b.n	3418a196 <_printf_float+0x3ee>
3418a1ac:	2301      	movs	r3, #1
3418a1ae:	4642      	mov	r2, r8
3418a1b0:	e7e1      	b.n	3418a176 <_printf_float+0x3ce>
3418a1b2:	2301      	movs	r3, #1
3418a1b4:	464a      	mov	r2, r9
3418a1b6:	4631      	mov	r1, r6
3418a1b8:	4628      	mov	r0, r5
3418a1ba:	47b8      	blx	r7
3418a1bc:	3001      	adds	r0, #1
3418a1be:	f43f ae3d 	beq.w	34189e3c <_printf_float+0x94>
3418a1c2:	f108 0801 	add.w	r8, r8, #1
3418a1c6:	68e3      	ldr	r3, [r4, #12]
3418a1c8:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418a1ca:	1a5b      	subs	r3, r3, r1
3418a1cc:	4543      	cmp	r3, r8
3418a1ce:	dcf0      	bgt.n	3418a1b2 <_printf_float+0x40a>
3418a1d0:	e6f6      	b.n	34189fc0 <_printf_float+0x218>
3418a1d2:	f04f 0800 	mov.w	r8, #0
3418a1d6:	f104 0919 	add.w	r9, r4, #25
3418a1da:	e7f4      	b.n	3418a1c6 <_printf_float+0x41e>

3418a1dc <_printf_common>:
3418a1dc:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
3418a1e0:	4616      	mov	r6, r2
3418a1e2:	4698      	mov	r8, r3
3418a1e4:	688a      	ldr	r2, [r1, #8]
3418a1e6:	4607      	mov	r7, r0
3418a1e8:	690b      	ldr	r3, [r1, #16]
3418a1ea:	460c      	mov	r4, r1
3418a1ec:	f8dd 9020 	ldr.w	r9, [sp, #32]
3418a1f0:	4293      	cmp	r3, r2
3418a1f2:	bfb8      	it	lt
3418a1f4:	4613      	movlt	r3, r2
3418a1f6:	6033      	str	r3, [r6, #0]
3418a1f8:	f891 2043 	ldrb.w	r2, [r1, #67]	@ 0x43
3418a1fc:	b10a      	cbz	r2, 3418a202 <_printf_common+0x26>
3418a1fe:	3301      	adds	r3, #1
3418a200:	6033      	str	r3, [r6, #0]
3418a202:	6823      	ldr	r3, [r4, #0]
3418a204:	0699      	lsls	r1, r3, #26
3418a206:	bf42      	ittt	mi
3418a208:	6833      	ldrmi	r3, [r6, #0]
3418a20a:	3302      	addmi	r3, #2
3418a20c:	6033      	strmi	r3, [r6, #0]
3418a20e:	6825      	ldr	r5, [r4, #0]
3418a210:	f015 0506 	ands.w	r5, r5, #6
3418a214:	d106      	bne.n	3418a224 <_printf_common+0x48>
3418a216:	f104 0a19 	add.w	sl, r4, #25
3418a21a:	68e3      	ldr	r3, [r4, #12]
3418a21c:	6832      	ldr	r2, [r6, #0]
3418a21e:	1a9b      	subs	r3, r3, r2
3418a220:	42ab      	cmp	r3, r5
3418a222:	dc2b      	bgt.n	3418a27c <_printf_common+0xa0>
3418a224:	f894 3043 	ldrb.w	r3, [r4, #67]	@ 0x43
3418a228:	6822      	ldr	r2, [r4, #0]
3418a22a:	3b00      	subs	r3, #0
3418a22c:	bf18      	it	ne
3418a22e:	2301      	movne	r3, #1
3418a230:	0692      	lsls	r2, r2, #26
3418a232:	d430      	bmi.n	3418a296 <_printf_common+0xba>
3418a234:	f104 0243 	add.w	r2, r4, #67	@ 0x43
3418a238:	4641      	mov	r1, r8
3418a23a:	4638      	mov	r0, r7
3418a23c:	47c8      	blx	r9
3418a23e:	3001      	adds	r0, #1
3418a240:	d023      	beq.n	3418a28a <_printf_common+0xae>
3418a242:	6823      	ldr	r3, [r4, #0]
3418a244:	341a      	adds	r4, #26
3418a246:	f854 2c0a 	ldr.w	r2, [r4, #-10]
3418a24a:	f003 0306 	and.w	r3, r3, #6
3418a24e:	2b04      	cmp	r3, #4
3418a250:	bf0a      	itet	eq
3418a252:	f854 5c0e 	ldreq.w	r5, [r4, #-14]
3418a256:	2500      	movne	r5, #0
3418a258:	6833      	ldreq	r3, [r6, #0]
3418a25a:	f04f 0600 	mov.w	r6, #0
3418a25e:	bf08      	it	eq
3418a260:	1aed      	subeq	r5, r5, r3
3418a262:	f854 3c12 	ldr.w	r3, [r4, #-18]
3418a266:	bf08      	it	eq
3418a268:	ea25 75e5 	biceq.w	r5, r5, r5, asr #31
3418a26c:	4293      	cmp	r3, r2
3418a26e:	bfc4      	itt	gt
3418a270:	1a9b      	subgt	r3, r3, r2
3418a272:	18ed      	addgt	r5, r5, r3
3418a274:	42b5      	cmp	r5, r6
3418a276:	d11a      	bne.n	3418a2ae <_printf_common+0xd2>
3418a278:	2000      	movs	r0, #0
3418a27a:	e008      	b.n	3418a28e <_printf_common+0xb2>
3418a27c:	2301      	movs	r3, #1
3418a27e:	4652      	mov	r2, sl
3418a280:	4641      	mov	r1, r8
3418a282:	4638      	mov	r0, r7
3418a284:	47c8      	blx	r9
3418a286:	3001      	adds	r0, #1
3418a288:	d103      	bne.n	3418a292 <_printf_common+0xb6>
3418a28a:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418a28e:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418a292:	3501      	adds	r5, #1
3418a294:	e7c1      	b.n	3418a21a <_printf_common+0x3e>
3418a296:	18e1      	adds	r1, r4, r3
3418a298:	1c5a      	adds	r2, r3, #1
3418a29a:	2030      	movs	r0, #48	@ 0x30
3418a29c:	3302      	adds	r3, #2
3418a29e:	4422      	add	r2, r4
3418a2a0:	f881 0043 	strb.w	r0, [r1, #67]	@ 0x43
3418a2a4:	f894 1045 	ldrb.w	r1, [r4, #69]	@ 0x45
3418a2a8:	f882 1043 	strb.w	r1, [r2, #67]	@ 0x43
3418a2ac:	e7c2      	b.n	3418a234 <_printf_common+0x58>
3418a2ae:	2301      	movs	r3, #1
3418a2b0:	4622      	mov	r2, r4
3418a2b2:	4641      	mov	r1, r8
3418a2b4:	4638      	mov	r0, r7
3418a2b6:	47c8      	blx	r9
3418a2b8:	3001      	adds	r0, #1
3418a2ba:	d0e6      	beq.n	3418a28a <_printf_common+0xae>
3418a2bc:	3601      	adds	r6, #1
3418a2be:	e7d9      	b.n	3418a274 <_printf_common+0x98>

3418a2c0 <_printf_i>:
3418a2c0:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
3418a2c4:	7e0d      	ldrb	r5, [r1, #24]
3418a2c6:	b085      	sub	sp, #20
3418a2c8:	4690      	mov	r8, r2
3418a2ca:	4607      	mov	r7, r0
3418a2cc:	2d78      	cmp	r5, #120	@ 0x78
3418a2ce:	460c      	mov	r4, r1
3418a2d0:	4699      	mov	r9, r3
3418a2d2:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
3418a2d4:	f101 0243 	add.w	r2, r1, #67	@ 0x43
3418a2d8:	d807      	bhi.n	3418a2ea <_printf_i+0x2a>
3418a2da:	2d62      	cmp	r5, #98	@ 0x62
3418a2dc:	d80a      	bhi.n	3418a2f4 <_printf_i+0x34>
3418a2de:	2d00      	cmp	r5, #0
3418a2e0:	f000 80d7 	beq.w	3418a492 <_printf_i+0x1d2>
3418a2e4:	2d58      	cmp	r5, #88	@ 0x58
3418a2e6:	f000 80bc 	beq.w	3418a462 <_printf_i+0x1a2>
3418a2ea:	f104 0642 	add.w	r6, r4, #66	@ 0x42
3418a2ee:	f884 5042 	strb.w	r5, [r4, #66]	@ 0x42
3418a2f2:	e03b      	b.n	3418a36c <_printf_i+0xac>
3418a2f4:	f1a5 0363 	sub.w	r3, r5, #99	@ 0x63
3418a2f8:	2b15      	cmp	r3, #21
3418a2fa:	d8f6      	bhi.n	3418a2ea <_printf_i+0x2a>
3418a2fc:	a101      	add	r1, pc, #4	@ (adr r1, 3418a304 <_printf_i+0x44>)
3418a2fe:	f851 f023 	ldr.w	pc, [r1, r3, lsl #2]
3418a302:	bf00      	nop
3418a304:	3418a35d 	.word	0x3418a35d
3418a308:	3418a371 	.word	0x3418a371
3418a30c:	3418a2eb 	.word	0x3418a2eb
3418a310:	3418a2eb 	.word	0x3418a2eb
3418a314:	3418a2eb 	.word	0x3418a2eb
3418a318:	3418a2eb 	.word	0x3418a2eb
3418a31c:	3418a371 	.word	0x3418a371
3418a320:	3418a2eb 	.word	0x3418a2eb
3418a324:	3418a2eb 	.word	0x3418a2eb
3418a328:	3418a2eb 	.word	0x3418a2eb
3418a32c:	3418a2eb 	.word	0x3418a2eb
3418a330:	3418a479 	.word	0x3418a479
3418a334:	3418a39b 	.word	0x3418a39b
3418a338:	3418a42b 	.word	0x3418a42b
3418a33c:	3418a2eb 	.word	0x3418a2eb
3418a340:	3418a2eb 	.word	0x3418a2eb
3418a344:	3418a49b 	.word	0x3418a49b
3418a348:	3418a2eb 	.word	0x3418a2eb
3418a34c:	3418a39b 	.word	0x3418a39b
3418a350:	3418a2eb 	.word	0x3418a2eb
3418a354:	3418a2eb 	.word	0x3418a2eb
3418a358:	3418a433 	.word	0x3418a433
3418a35c:	6833      	ldr	r3, [r6, #0]
3418a35e:	1d1a      	adds	r2, r3, #4
3418a360:	681b      	ldr	r3, [r3, #0]
3418a362:	6032      	str	r2, [r6, #0]
3418a364:	f104 0642 	add.w	r6, r4, #66	@ 0x42
3418a368:	f884 3042 	strb.w	r3, [r4, #66]	@ 0x42
3418a36c:	2301      	movs	r3, #1
3418a36e:	e0a1      	b.n	3418a4b4 <_printf_i+0x1f4>
3418a370:	6833      	ldr	r3, [r6, #0]
3418a372:	6820      	ldr	r0, [r4, #0]
3418a374:	1d19      	adds	r1, r3, #4
3418a376:	6031      	str	r1, [r6, #0]
3418a378:	0606      	lsls	r6, r0, #24
3418a37a:	d501      	bpl.n	3418a380 <_printf_i+0xc0>
3418a37c:	681d      	ldr	r5, [r3, #0]
3418a37e:	e003      	b.n	3418a388 <_printf_i+0xc8>
3418a380:	0645      	lsls	r5, r0, #25
3418a382:	d5fb      	bpl.n	3418a37c <_printf_i+0xbc>
3418a384:	f9b3 5000 	ldrsh.w	r5, [r3]
3418a388:	2d00      	cmp	r5, #0
3418a38a:	da03      	bge.n	3418a394 <_printf_i+0xd4>
3418a38c:	232d      	movs	r3, #45	@ 0x2d
3418a38e:	426d      	negs	r5, r5
3418a390:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
3418a394:	485b      	ldr	r0, [pc, #364]	@ (3418a504 <_printf_i+0x244>)
3418a396:	230a      	movs	r3, #10
3418a398:	e011      	b.n	3418a3be <_printf_i+0xfe>
3418a39a:	6821      	ldr	r1, [r4, #0]
3418a39c:	6833      	ldr	r3, [r6, #0]
3418a39e:	0608      	lsls	r0, r1, #24
3418a3a0:	f853 5b04 	ldr.w	r5, [r3], #4
3418a3a4:	d402      	bmi.n	3418a3ac <_printf_i+0xec>
3418a3a6:	0649      	lsls	r1, r1, #25
3418a3a8:	bf48      	it	mi
3418a3aa:	b2ad      	uxthmi	r5, r5
3418a3ac:	6033      	str	r3, [r6, #0]
3418a3ae:	7e23      	ldrb	r3, [r4, #24]
3418a3b0:	4854      	ldr	r0, [pc, #336]	@ (3418a504 <_printf_i+0x244>)
3418a3b2:	2b6f      	cmp	r3, #111	@ 0x6f
3418a3b4:	d15c      	bne.n	3418a470 <_printf_i+0x1b0>
3418a3b6:	2308      	movs	r3, #8
3418a3b8:	2100      	movs	r1, #0
3418a3ba:	f884 1043 	strb.w	r1, [r4, #67]	@ 0x43
3418a3be:	6866      	ldr	r6, [r4, #4]
3418a3c0:	2e00      	cmp	r6, #0
3418a3c2:	60a6      	str	r6, [r4, #8]
3418a3c4:	db05      	blt.n	3418a3d2 <_printf_i+0x112>
3418a3c6:	6821      	ldr	r1, [r4, #0]
3418a3c8:	432e      	orrs	r6, r5
3418a3ca:	f021 0104 	bic.w	r1, r1, #4
3418a3ce:	6021      	str	r1, [r4, #0]
3418a3d0:	d050      	beq.n	3418a474 <_printf_i+0x1b4>
3418a3d2:	4616      	mov	r6, r2
3418a3d4:	fbb5 f1f3 	udiv	r1, r5, r3
3418a3d8:	fb03 5c11 	mls	ip, r3, r1, r5
3418a3dc:	f810 c00c 	ldrb.w	ip, [r0, ip]
3418a3e0:	f806 cd01 	strb.w	ip, [r6, #-1]!
3418a3e4:	46ac      	mov	ip, r5
3418a3e6:	460d      	mov	r5, r1
3418a3e8:	4563      	cmp	r3, ip
3418a3ea:	d9f3      	bls.n	3418a3d4 <_printf_i+0x114>
3418a3ec:	2b08      	cmp	r3, #8
3418a3ee:	d10b      	bne.n	3418a408 <_printf_i+0x148>
3418a3f0:	6823      	ldr	r3, [r4, #0]
3418a3f2:	07db      	lsls	r3, r3, #31
3418a3f4:	d508      	bpl.n	3418a408 <_printf_i+0x148>
3418a3f6:	6923      	ldr	r3, [r4, #16]
3418a3f8:	6861      	ldr	r1, [r4, #4]
3418a3fa:	4299      	cmp	r1, r3
3418a3fc:	bfde      	ittt	le
3418a3fe:	2330      	movle	r3, #48	@ 0x30
3418a400:	f806 3c01 	strble.w	r3, [r6, #-1]
3418a404:	f106 36ff 	addle.w	r6, r6, #4294967295	@ 0xffffffff
3418a408:	1b92      	subs	r2, r2, r6
3418a40a:	6122      	str	r2, [r4, #16]
3418a40c:	4643      	mov	r3, r8
3418a40e:	aa03      	add	r2, sp, #12
3418a410:	4621      	mov	r1, r4
3418a412:	4638      	mov	r0, r7
3418a414:	f8cd 9000 	str.w	r9, [sp]
3418a418:	f7ff fee0 	bl	3418a1dc <_printf_common>
3418a41c:	3001      	adds	r0, #1
3418a41e:	d14e      	bne.n	3418a4be <_printf_i+0x1fe>
3418a420:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418a424:	b005      	add	sp, #20
3418a426:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418a42a:	6823      	ldr	r3, [r4, #0]
3418a42c:	f043 0320 	orr.w	r3, r3, #32
3418a430:	6023      	str	r3, [r4, #0]
3418a432:	2578      	movs	r5, #120	@ 0x78
3418a434:	4834      	ldr	r0, [pc, #208]	@ (3418a508 <_printf_i+0x248>)
3418a436:	6823      	ldr	r3, [r4, #0]
3418a438:	f884 5045 	strb.w	r5, [r4, #69]	@ 0x45
3418a43c:	f013 0f80 	tst.w	r3, #128	@ 0x80
3418a440:	6831      	ldr	r1, [r6, #0]
3418a442:	f851 5b04 	ldr.w	r5, [r1], #4
3418a446:	d103      	bne.n	3418a450 <_printf_i+0x190>
3418a448:	f013 0f40 	tst.w	r3, #64	@ 0x40
3418a44c:	bf18      	it	ne
3418a44e:	b2ad      	uxthne	r5, r5
3418a450:	6031      	str	r1, [r6, #0]
3418a452:	07d9      	lsls	r1, r3, #31
3418a454:	bf44      	itt	mi
3418a456:	f043 0320 	orrmi.w	r3, r3, #32
3418a45a:	6023      	strmi	r3, [r4, #0]
3418a45c:	b11d      	cbz	r5, 3418a466 <_printf_i+0x1a6>
3418a45e:	2310      	movs	r3, #16
3418a460:	e7aa      	b.n	3418a3b8 <_printf_i+0xf8>
3418a462:	4828      	ldr	r0, [pc, #160]	@ (3418a504 <_printf_i+0x244>)
3418a464:	e7e7      	b.n	3418a436 <_printf_i+0x176>
3418a466:	6823      	ldr	r3, [r4, #0]
3418a468:	f023 0320 	bic.w	r3, r3, #32
3418a46c:	6023      	str	r3, [r4, #0]
3418a46e:	e7f6      	b.n	3418a45e <_printf_i+0x19e>
3418a470:	230a      	movs	r3, #10
3418a472:	e7a1      	b.n	3418a3b8 <_printf_i+0xf8>
3418a474:	4616      	mov	r6, r2
3418a476:	e7b9      	b.n	3418a3ec <_printf_i+0x12c>
3418a478:	6833      	ldr	r3, [r6, #0]
3418a47a:	6825      	ldr	r5, [r4, #0]
3418a47c:	1d18      	adds	r0, r3, #4
3418a47e:	6961      	ldr	r1, [r4, #20]
3418a480:	6030      	str	r0, [r6, #0]
3418a482:	062e      	lsls	r6, r5, #24
3418a484:	681b      	ldr	r3, [r3, #0]
3418a486:	d501      	bpl.n	3418a48c <_printf_i+0x1cc>
3418a488:	6019      	str	r1, [r3, #0]
3418a48a:	e002      	b.n	3418a492 <_printf_i+0x1d2>
3418a48c:	0668      	lsls	r0, r5, #25
3418a48e:	d5fb      	bpl.n	3418a488 <_printf_i+0x1c8>
3418a490:	8019      	strh	r1, [r3, #0]
3418a492:	2300      	movs	r3, #0
3418a494:	4616      	mov	r6, r2
3418a496:	6123      	str	r3, [r4, #16]
3418a498:	e7b8      	b.n	3418a40c <_printf_i+0x14c>
3418a49a:	6833      	ldr	r3, [r6, #0]
3418a49c:	2100      	movs	r1, #0
3418a49e:	1d1a      	adds	r2, r3, #4
3418a4a0:	6032      	str	r2, [r6, #0]
3418a4a2:	681e      	ldr	r6, [r3, #0]
3418a4a4:	6862      	ldr	r2, [r4, #4]
3418a4a6:	4630      	mov	r0, r6
3418a4a8:	f000 fab9 	bl	3418aa1e <memchr>
3418a4ac:	b108      	cbz	r0, 3418a4b2 <_printf_i+0x1f2>
3418a4ae:	1b80      	subs	r0, r0, r6
3418a4b0:	6060      	str	r0, [r4, #4]
3418a4b2:	6863      	ldr	r3, [r4, #4]
3418a4b4:	6123      	str	r3, [r4, #16]
3418a4b6:	2300      	movs	r3, #0
3418a4b8:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
3418a4bc:	e7a6      	b.n	3418a40c <_printf_i+0x14c>
3418a4be:	6923      	ldr	r3, [r4, #16]
3418a4c0:	4632      	mov	r2, r6
3418a4c2:	4641      	mov	r1, r8
3418a4c4:	4638      	mov	r0, r7
3418a4c6:	47c8      	blx	r9
3418a4c8:	3001      	adds	r0, #1
3418a4ca:	d0a9      	beq.n	3418a420 <_printf_i+0x160>
3418a4cc:	6823      	ldr	r3, [r4, #0]
3418a4ce:	079b      	lsls	r3, r3, #30
3418a4d0:	d413      	bmi.n	3418a4fa <_printf_i+0x23a>
3418a4d2:	68e0      	ldr	r0, [r4, #12]
3418a4d4:	9b03      	ldr	r3, [sp, #12]
3418a4d6:	4298      	cmp	r0, r3
3418a4d8:	bfb8      	it	lt
3418a4da:	4618      	movlt	r0, r3
3418a4dc:	e7a2      	b.n	3418a424 <_printf_i+0x164>
3418a4de:	2301      	movs	r3, #1
3418a4e0:	4632      	mov	r2, r6
3418a4e2:	4641      	mov	r1, r8
3418a4e4:	4638      	mov	r0, r7
3418a4e6:	47c8      	blx	r9
3418a4e8:	3001      	adds	r0, #1
3418a4ea:	d099      	beq.n	3418a420 <_printf_i+0x160>
3418a4ec:	3501      	adds	r5, #1
3418a4ee:	68e3      	ldr	r3, [r4, #12]
3418a4f0:	9903      	ldr	r1, [sp, #12]
3418a4f2:	1a5b      	subs	r3, r3, r1
3418a4f4:	42ab      	cmp	r3, r5
3418a4f6:	dcf2      	bgt.n	3418a4de <_printf_i+0x21e>
3418a4f8:	e7eb      	b.n	3418a4d2 <_printf_i+0x212>
3418a4fa:	2500      	movs	r5, #0
3418a4fc:	f104 0619 	add.w	r6, r4, #25
3418a500:	e7f5      	b.n	3418a4ee <_printf_i+0x22e>
3418a502:	bf00      	nop
3418a504:	3418ef92 	.word	0x3418ef92
3418a508:	3418efa3 	.word	0x3418efa3

3418a50c <std>:
3418a50c:	2300      	movs	r3, #0
3418a50e:	b510      	push	{r4, lr}
3418a510:	4604      	mov	r4, r0
3418a512:	6083      	str	r3, [r0, #8]
3418a514:	8181      	strh	r1, [r0, #12]
3418a516:	4619      	mov	r1, r3
3418a518:	6643      	str	r3, [r0, #100]	@ 0x64
3418a51a:	81c2      	strh	r2, [r0, #14]
3418a51c:	2208      	movs	r2, #8
3418a51e:	6183      	str	r3, [r0, #24]
3418a520:	e9c0 3300 	strd	r3, r3, [r0]
3418a524:	e9c0 3304 	strd	r3, r3, [r0, #16]
3418a528:	305c      	adds	r0, #92	@ 0x5c
3418a52a:	f000 f9f9 	bl	3418a920 <memset>
3418a52e:	4b0d      	ldr	r3, [pc, #52]	@ (3418a564 <std+0x58>)
3418a530:	6224      	str	r4, [r4, #32]
3418a532:	6263      	str	r3, [r4, #36]	@ 0x24
3418a534:	4b0c      	ldr	r3, [pc, #48]	@ (3418a568 <std+0x5c>)
3418a536:	62a3      	str	r3, [r4, #40]	@ 0x28
3418a538:	4b0c      	ldr	r3, [pc, #48]	@ (3418a56c <std+0x60>)
3418a53a:	62e3      	str	r3, [r4, #44]	@ 0x2c
3418a53c:	4b0c      	ldr	r3, [pc, #48]	@ (3418a570 <std+0x64>)
3418a53e:	6323      	str	r3, [r4, #48]	@ 0x30
3418a540:	4b0c      	ldr	r3, [pc, #48]	@ (3418a574 <std+0x68>)
3418a542:	429c      	cmp	r4, r3
3418a544:	d006      	beq.n	3418a554 <std+0x48>
3418a546:	f103 0268 	add.w	r2, r3, #104	@ 0x68
3418a54a:	4294      	cmp	r4, r2
3418a54c:	d002      	beq.n	3418a554 <std+0x48>
3418a54e:	33d0      	adds	r3, #208	@ 0xd0
3418a550:	429c      	cmp	r4, r3
3418a552:	d105      	bne.n	3418a560 <std+0x54>
3418a554:	f104 0058 	add.w	r0, r4, #88	@ 0x58
3418a558:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418a55c:	f000 ba5c 	b.w	3418aa18 <__retarget_lock_init_recursive>
3418a560:	bd10      	pop	{r4, pc}
3418a562:	bf00      	nop
3418a564:	3418a775 	.word	0x3418a775
3418a568:	3418a797 	.word	0x3418a797
3418a56c:	3418a7cf 	.word	0x3418a7cf
3418a570:	3418a7f5 	.word	0x3418a7f5
3418a574:	341ca6f8 	.word	0x341ca6f8

3418a578 <stdio_exit_handler>:
3418a578:	4a02      	ldr	r2, [pc, #8]	@ (3418a584 <stdio_exit_handler+0xc>)
3418a57a:	4903      	ldr	r1, [pc, #12]	@ (3418a588 <stdio_exit_handler+0x10>)
3418a57c:	4803      	ldr	r0, [pc, #12]	@ (3418a58c <stdio_exit_handler+0x14>)
3418a57e:	f000 b86b 	b.w	3418a658 <_fwalk_sglue>
3418a582:	bf00      	nop
3418a584:	341c3814 	.word	0x341c3814
3418a588:	3418c299 	.word	0x3418c299
3418a58c:	341c3824 	.word	0x341c3824

3418a590 <cleanup_stdio>:
3418a590:	6841      	ldr	r1, [r0, #4]
3418a592:	4b0c      	ldr	r3, [pc, #48]	@ (3418a5c4 <cleanup_stdio+0x34>)
3418a594:	4299      	cmp	r1, r3
3418a596:	b510      	push	{r4, lr}
3418a598:	4604      	mov	r4, r0
3418a59a:	d001      	beq.n	3418a5a0 <cleanup_stdio+0x10>
3418a59c:	f001 fe7c 	bl	3418c298 <_fflush_r>
3418a5a0:	68a1      	ldr	r1, [r4, #8]
3418a5a2:	4b09      	ldr	r3, [pc, #36]	@ (3418a5c8 <cleanup_stdio+0x38>)
3418a5a4:	4299      	cmp	r1, r3
3418a5a6:	d002      	beq.n	3418a5ae <cleanup_stdio+0x1e>
3418a5a8:	4620      	mov	r0, r4
3418a5aa:	f001 fe75 	bl	3418c298 <_fflush_r>
3418a5ae:	68e1      	ldr	r1, [r4, #12]
3418a5b0:	4b06      	ldr	r3, [pc, #24]	@ (3418a5cc <cleanup_stdio+0x3c>)
3418a5b2:	4299      	cmp	r1, r3
3418a5b4:	d004      	beq.n	3418a5c0 <cleanup_stdio+0x30>
3418a5b6:	4620      	mov	r0, r4
3418a5b8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418a5bc:	f001 be6c 	b.w	3418c298 <_fflush_r>
3418a5c0:	bd10      	pop	{r4, pc}
3418a5c2:	bf00      	nop
3418a5c4:	341ca6f8 	.word	0x341ca6f8
3418a5c8:	341ca760 	.word	0x341ca760
3418a5cc:	341ca7c8 	.word	0x341ca7c8

3418a5d0 <global_stdio_init.part.0>:
3418a5d0:	4b0c      	ldr	r3, [pc, #48]	@ (3418a604 <global_stdio_init.part.0+0x34>)
3418a5d2:	2104      	movs	r1, #4
3418a5d4:	4a0c      	ldr	r2, [pc, #48]	@ (3418a608 <global_stdio_init.part.0+0x38>)
3418a5d6:	480d      	ldr	r0, [pc, #52]	@ (3418a60c <global_stdio_init.part.0+0x3c>)
3418a5d8:	b510      	push	{r4, lr}
3418a5da:	601a      	str	r2, [r3, #0]
3418a5dc:	2200      	movs	r2, #0
3418a5de:	f7ff ff95 	bl	3418a50c <std>
3418a5e2:	4b0a      	ldr	r3, [pc, #40]	@ (3418a60c <global_stdio_init.part.0+0x3c>)
3418a5e4:	2201      	movs	r2, #1
3418a5e6:	2109      	movs	r1, #9
3418a5e8:	461c      	mov	r4, r3
3418a5ea:	f103 0068 	add.w	r0, r3, #104	@ 0x68
3418a5ee:	f7ff ff8d 	bl	3418a50c <std>
3418a5f2:	2202      	movs	r2, #2
3418a5f4:	f104 00d0 	add.w	r0, r4, #208	@ 0xd0
3418a5f8:	2112      	movs	r1, #18
3418a5fa:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418a5fe:	f7ff bf85 	b.w	3418a50c <std>
3418a602:	bf00      	nop
3418a604:	341ca830 	.word	0x341ca830
3418a608:	3418a579 	.word	0x3418a579
3418a60c:	341ca6f8 	.word	0x341ca6f8

3418a610 <__sfp_lock_acquire>:
3418a610:	4801      	ldr	r0, [pc, #4]	@ (3418a618 <__sfp_lock_acquire+0x8>)
3418a612:	f000 ba02 	b.w	3418aa1a <__retarget_lock_acquire_recursive>
3418a616:	bf00      	nop
3418a618:	341ca839 	.word	0x341ca839

3418a61c <__sfp_lock_release>:
3418a61c:	4801      	ldr	r0, [pc, #4]	@ (3418a624 <__sfp_lock_release+0x8>)
3418a61e:	f000 b9fd 	b.w	3418aa1c <__retarget_lock_release_recursive>
3418a622:	bf00      	nop
3418a624:	341ca839 	.word	0x341ca839

3418a628 <__sinit>:
3418a628:	b510      	push	{r4, lr}
3418a62a:	4604      	mov	r4, r0
3418a62c:	f7ff fff0 	bl	3418a610 <__sfp_lock_acquire>
3418a630:	6a23      	ldr	r3, [r4, #32]
3418a632:	b11b      	cbz	r3, 3418a63c <__sinit+0x14>
3418a634:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418a638:	f7ff bff0 	b.w	3418a61c <__sfp_lock_release>
3418a63c:	4b04      	ldr	r3, [pc, #16]	@ (3418a650 <__sinit+0x28>)
3418a63e:	6223      	str	r3, [r4, #32]
3418a640:	4b04      	ldr	r3, [pc, #16]	@ (3418a654 <__sinit+0x2c>)
3418a642:	681b      	ldr	r3, [r3, #0]
3418a644:	2b00      	cmp	r3, #0
3418a646:	d1f5      	bne.n	3418a634 <__sinit+0xc>
3418a648:	f7ff ffc2 	bl	3418a5d0 <global_stdio_init.part.0>
3418a64c:	e7f2      	b.n	3418a634 <__sinit+0xc>
3418a64e:	bf00      	nop
3418a650:	3418a591 	.word	0x3418a591
3418a654:	341ca830 	.word	0x341ca830

3418a658 <_fwalk_sglue>:
3418a658:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418a65c:	4607      	mov	r7, r0
3418a65e:	4688      	mov	r8, r1
3418a660:	4614      	mov	r4, r2
3418a662:	2600      	movs	r6, #0
3418a664:	e9d4 9501 	ldrd	r9, r5, [r4, #4]
3418a668:	f1b9 0901 	subs.w	r9, r9, #1
3418a66c:	d505      	bpl.n	3418a67a <_fwalk_sglue+0x22>
3418a66e:	6824      	ldr	r4, [r4, #0]
3418a670:	2c00      	cmp	r4, #0
3418a672:	d1f7      	bne.n	3418a664 <_fwalk_sglue+0xc>
3418a674:	4630      	mov	r0, r6
3418a676:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418a67a:	89ab      	ldrh	r3, [r5, #12]
3418a67c:	2b01      	cmp	r3, #1
3418a67e:	d907      	bls.n	3418a690 <_fwalk_sglue+0x38>
3418a680:	f9b5 300e 	ldrsh.w	r3, [r5, #14]
3418a684:	3301      	adds	r3, #1
3418a686:	d003      	beq.n	3418a690 <_fwalk_sglue+0x38>
3418a688:	4629      	mov	r1, r5
3418a68a:	4638      	mov	r0, r7
3418a68c:	47c0      	blx	r8
3418a68e:	4306      	orrs	r6, r0
3418a690:	3568      	adds	r5, #104	@ 0x68
3418a692:	e7e9      	b.n	3418a668 <_fwalk_sglue+0x10>

3418a694 <iprintf>:
3418a694:	b40f      	push	{r0, r1, r2, r3}
3418a696:	b507      	push	{r0, r1, r2, lr}
3418a698:	4906      	ldr	r1, [pc, #24]	@ (3418a6b4 <iprintf+0x20>)
3418a69a:	ab04      	add	r3, sp, #16
3418a69c:	6808      	ldr	r0, [r1, #0]
3418a69e:	f853 2b04 	ldr.w	r2, [r3], #4
3418a6a2:	6881      	ldr	r1, [r0, #8]
3418a6a4:	9301      	str	r3, [sp, #4]
3418a6a6:	f001 fc63 	bl	3418bf70 <_vfiprintf_r>
3418a6aa:	b003      	add	sp, #12
3418a6ac:	f85d eb04 	ldr.w	lr, [sp], #4
3418a6b0:	b004      	add	sp, #16
3418a6b2:	4770      	bx	lr
3418a6b4:	341c3820 	.word	0x341c3820

3418a6b8 <_puts_r>:
3418a6b8:	6a03      	ldr	r3, [r0, #32]
3418a6ba:	b570      	push	{r4, r5, r6, lr}
3418a6bc:	4605      	mov	r5, r0
3418a6be:	460e      	mov	r6, r1
3418a6c0:	6884      	ldr	r4, [r0, #8]
3418a6c2:	b90b      	cbnz	r3, 3418a6c8 <_puts_r+0x10>
3418a6c4:	f7ff ffb0 	bl	3418a628 <__sinit>
3418a6c8:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418a6ca:	07db      	lsls	r3, r3, #31
3418a6cc:	d405      	bmi.n	3418a6da <_puts_r+0x22>
3418a6ce:	89a3      	ldrh	r3, [r4, #12]
3418a6d0:	0598      	lsls	r0, r3, #22
3418a6d2:	d402      	bmi.n	3418a6da <_puts_r+0x22>
3418a6d4:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418a6d6:	f000 f9a0 	bl	3418aa1a <__retarget_lock_acquire_recursive>
3418a6da:	89a3      	ldrh	r3, [r4, #12]
3418a6dc:	0719      	lsls	r1, r3, #28
3418a6de:	d502      	bpl.n	3418a6e6 <_puts_r+0x2e>
3418a6e0:	6923      	ldr	r3, [r4, #16]
3418a6e2:	2b00      	cmp	r3, #0
3418a6e4:	d135      	bne.n	3418a752 <_puts_r+0x9a>
3418a6e6:	4621      	mov	r1, r4
3418a6e8:	4628      	mov	r0, r5
3418a6ea:	f000 f8c5 	bl	3418a878 <__swsetup_r>
3418a6ee:	b380      	cbz	r0, 3418a752 <_puts_r+0x9a>
3418a6f0:	f04f 35ff 	mov.w	r5, #4294967295	@ 0xffffffff
3418a6f4:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418a6f6:	07da      	lsls	r2, r3, #31
3418a6f8:	d405      	bmi.n	3418a706 <_puts_r+0x4e>
3418a6fa:	89a3      	ldrh	r3, [r4, #12]
3418a6fc:	059b      	lsls	r3, r3, #22
3418a6fe:	d402      	bmi.n	3418a706 <_puts_r+0x4e>
3418a700:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418a702:	f000 f98b 	bl	3418aa1c <__retarget_lock_release_recursive>
3418a706:	4628      	mov	r0, r5
3418a708:	bd70      	pop	{r4, r5, r6, pc}
3418a70a:	2b00      	cmp	r3, #0
3418a70c:	da04      	bge.n	3418a718 <_puts_r+0x60>
3418a70e:	69a2      	ldr	r2, [r4, #24]
3418a710:	4293      	cmp	r3, r2
3418a712:	db17      	blt.n	3418a744 <_puts_r+0x8c>
3418a714:	290a      	cmp	r1, #10
3418a716:	d015      	beq.n	3418a744 <_puts_r+0x8c>
3418a718:	6823      	ldr	r3, [r4, #0]
3418a71a:	1c5a      	adds	r2, r3, #1
3418a71c:	6022      	str	r2, [r4, #0]
3418a71e:	7019      	strb	r1, [r3, #0]
3418a720:	68a3      	ldr	r3, [r4, #8]
3418a722:	f816 1f01 	ldrb.w	r1, [r6, #1]!
3418a726:	3b01      	subs	r3, #1
3418a728:	60a3      	str	r3, [r4, #8]
3418a72a:	2900      	cmp	r1, #0
3418a72c:	d1ed      	bne.n	3418a70a <_puts_r+0x52>
3418a72e:	2b00      	cmp	r3, #0
3418a730:	da11      	bge.n	3418a756 <_puts_r+0x9e>
3418a732:	4622      	mov	r2, r4
3418a734:	210a      	movs	r1, #10
3418a736:	4628      	mov	r0, r5
3418a738:	f000 f860 	bl	3418a7fc <__swbuf_r>
3418a73c:	3001      	adds	r0, #1
3418a73e:	d0d7      	beq.n	3418a6f0 <_puts_r+0x38>
3418a740:	250a      	movs	r5, #10
3418a742:	e7d7      	b.n	3418a6f4 <_puts_r+0x3c>
3418a744:	4622      	mov	r2, r4
3418a746:	4628      	mov	r0, r5
3418a748:	f000 f858 	bl	3418a7fc <__swbuf_r>
3418a74c:	3001      	adds	r0, #1
3418a74e:	d1e7      	bne.n	3418a720 <_puts_r+0x68>
3418a750:	e7ce      	b.n	3418a6f0 <_puts_r+0x38>
3418a752:	3e01      	subs	r6, #1
3418a754:	e7e4      	b.n	3418a720 <_puts_r+0x68>
3418a756:	6823      	ldr	r3, [r4, #0]
3418a758:	1c5a      	adds	r2, r3, #1
3418a75a:	6022      	str	r2, [r4, #0]
3418a75c:	220a      	movs	r2, #10
3418a75e:	701a      	strb	r2, [r3, #0]
3418a760:	e7ee      	b.n	3418a740 <_puts_r+0x88>
	...

3418a764 <puts>:
3418a764:	4b02      	ldr	r3, [pc, #8]	@ (3418a770 <puts+0xc>)
3418a766:	4601      	mov	r1, r0
3418a768:	6818      	ldr	r0, [r3, #0]
3418a76a:	f7ff bfa5 	b.w	3418a6b8 <_puts_r>
3418a76e:	bf00      	nop
3418a770:	341c3820 	.word	0x341c3820

3418a774 <__sread>:
3418a774:	b510      	push	{r4, lr}
3418a776:	460c      	mov	r4, r1
3418a778:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a77c:	f000 f8fe 	bl	3418a97c <_read_r>
3418a780:	2800      	cmp	r0, #0
3418a782:	bfab      	itete	ge
3418a784:	6d63      	ldrge	r3, [r4, #84]	@ 0x54
3418a786:	89a3      	ldrhlt	r3, [r4, #12]
3418a788:	181b      	addge	r3, r3, r0
3418a78a:	f423 5380 	biclt.w	r3, r3, #4096	@ 0x1000
3418a78e:	bfac      	ite	ge
3418a790:	6563      	strge	r3, [r4, #84]	@ 0x54
3418a792:	81a3      	strhlt	r3, [r4, #12]
3418a794:	bd10      	pop	{r4, pc}

3418a796 <__swrite>:
3418a796:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418a79a:	461f      	mov	r7, r3
3418a79c:	898b      	ldrh	r3, [r1, #12]
3418a79e:	4605      	mov	r5, r0
3418a7a0:	460c      	mov	r4, r1
3418a7a2:	05db      	lsls	r3, r3, #23
3418a7a4:	4616      	mov	r6, r2
3418a7a6:	d505      	bpl.n	3418a7b4 <__swrite+0x1e>
3418a7a8:	2302      	movs	r3, #2
3418a7aa:	2200      	movs	r2, #0
3418a7ac:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a7b0:	f000 f8d2 	bl	3418a958 <_lseek_r>
3418a7b4:	89a3      	ldrh	r3, [r4, #12]
3418a7b6:	4632      	mov	r2, r6
3418a7b8:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418a7bc:	4628      	mov	r0, r5
3418a7be:	f423 5380 	bic.w	r3, r3, #4096	@ 0x1000
3418a7c2:	81a3      	strh	r3, [r4, #12]
3418a7c4:	463b      	mov	r3, r7
3418a7c6:	e8bd 41f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, lr}
3418a7ca:	f000 b8e9 	b.w	3418a9a0 <_write_r>

3418a7ce <__sseek>:
3418a7ce:	b510      	push	{r4, lr}
3418a7d0:	460c      	mov	r4, r1
3418a7d2:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a7d6:	f000 f8bf 	bl	3418a958 <_lseek_r>
3418a7da:	1c42      	adds	r2, r0, #1
3418a7dc:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a7e0:	bf15      	itete	ne
3418a7e2:	6560      	strne	r0, [r4, #84]	@ 0x54
3418a7e4:	f423 5380 	biceq.w	r3, r3, #4096	@ 0x1000
3418a7e8:	f443 5380 	orrne.w	r3, r3, #4096	@ 0x1000
3418a7ec:	81a3      	strheq	r3, [r4, #12]
3418a7ee:	bf18      	it	ne
3418a7f0:	81a3      	strhne	r3, [r4, #12]
3418a7f2:	bd10      	pop	{r4, pc}

3418a7f4 <__sclose>:
3418a7f4:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a7f8:	f000 b89e 	b.w	3418a938 <_close_r>

3418a7fc <__swbuf_r>:
3418a7fc:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418a7fe:	460e      	mov	r6, r1
3418a800:	4614      	mov	r4, r2
3418a802:	4605      	mov	r5, r0
3418a804:	b118      	cbz	r0, 3418a80e <__swbuf_r+0x12>
3418a806:	6a03      	ldr	r3, [r0, #32]
3418a808:	b90b      	cbnz	r3, 3418a80e <__swbuf_r+0x12>
3418a80a:	f7ff ff0d 	bl	3418a628 <__sinit>
3418a80e:	69a3      	ldr	r3, [r4, #24]
3418a810:	60a3      	str	r3, [r4, #8]
3418a812:	89a3      	ldrh	r3, [r4, #12]
3418a814:	071a      	lsls	r2, r3, #28
3418a816:	d501      	bpl.n	3418a81c <__swbuf_r+0x20>
3418a818:	6923      	ldr	r3, [r4, #16]
3418a81a:	b943      	cbnz	r3, 3418a82e <__swbuf_r+0x32>
3418a81c:	4621      	mov	r1, r4
3418a81e:	4628      	mov	r0, r5
3418a820:	f000 f82a 	bl	3418a878 <__swsetup_r>
3418a824:	b118      	cbz	r0, 3418a82e <__swbuf_r+0x32>
3418a826:	f04f 37ff 	mov.w	r7, #4294967295	@ 0xffffffff
3418a82a:	4638      	mov	r0, r7
3418a82c:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
3418a82e:	6823      	ldr	r3, [r4, #0]
3418a830:	b2f6      	uxtb	r6, r6
3418a832:	6922      	ldr	r2, [r4, #16]
3418a834:	4637      	mov	r7, r6
3418a836:	1a98      	subs	r0, r3, r2
3418a838:	6963      	ldr	r3, [r4, #20]
3418a83a:	4283      	cmp	r3, r0
3418a83c:	dc05      	bgt.n	3418a84a <__swbuf_r+0x4e>
3418a83e:	4621      	mov	r1, r4
3418a840:	4628      	mov	r0, r5
3418a842:	f001 fd29 	bl	3418c298 <_fflush_r>
3418a846:	2800      	cmp	r0, #0
3418a848:	d1ed      	bne.n	3418a826 <__swbuf_r+0x2a>
3418a84a:	68a3      	ldr	r3, [r4, #8]
3418a84c:	3b01      	subs	r3, #1
3418a84e:	60a3      	str	r3, [r4, #8]
3418a850:	6823      	ldr	r3, [r4, #0]
3418a852:	1c5a      	adds	r2, r3, #1
3418a854:	6022      	str	r2, [r4, #0]
3418a856:	701e      	strb	r6, [r3, #0]
3418a858:	1c43      	adds	r3, r0, #1
3418a85a:	6962      	ldr	r2, [r4, #20]
3418a85c:	429a      	cmp	r2, r3
3418a85e:	d004      	beq.n	3418a86a <__swbuf_r+0x6e>
3418a860:	89a3      	ldrh	r3, [r4, #12]
3418a862:	07db      	lsls	r3, r3, #31
3418a864:	d5e1      	bpl.n	3418a82a <__swbuf_r+0x2e>
3418a866:	2e0a      	cmp	r6, #10
3418a868:	d1df      	bne.n	3418a82a <__swbuf_r+0x2e>
3418a86a:	4621      	mov	r1, r4
3418a86c:	4628      	mov	r0, r5
3418a86e:	f001 fd13 	bl	3418c298 <_fflush_r>
3418a872:	2800      	cmp	r0, #0
3418a874:	d0d9      	beq.n	3418a82a <__swbuf_r+0x2e>
3418a876:	e7d6      	b.n	3418a826 <__swbuf_r+0x2a>

3418a878 <__swsetup_r>:
3418a878:	b538      	push	{r3, r4, r5, lr}
3418a87a:	4b28      	ldr	r3, [pc, #160]	@ (3418a91c <__swsetup_r+0xa4>)
3418a87c:	4605      	mov	r5, r0
3418a87e:	460c      	mov	r4, r1
3418a880:	6818      	ldr	r0, [r3, #0]
3418a882:	b118      	cbz	r0, 3418a88c <__swsetup_r+0x14>
3418a884:	6a03      	ldr	r3, [r0, #32]
3418a886:	b90b      	cbnz	r3, 3418a88c <__swsetup_r+0x14>
3418a888:	f7ff fece 	bl	3418a628 <__sinit>
3418a88c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a890:	071a      	lsls	r2, r3, #28
3418a892:	d421      	bmi.n	3418a8d8 <__swsetup_r+0x60>
3418a894:	06d8      	lsls	r0, r3, #27
3418a896:	d407      	bmi.n	3418a8a8 <__swsetup_r+0x30>
3418a898:	2209      	movs	r2, #9
3418a89a:	602a      	str	r2, [r5, #0]
3418a89c:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418a8a0:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418a8a4:	81a3      	strh	r3, [r4, #12]
3418a8a6:	e030      	b.n	3418a90a <__swsetup_r+0x92>
3418a8a8:	0759      	lsls	r1, r3, #29
3418a8aa:	d512      	bpl.n	3418a8d2 <__swsetup_r+0x5a>
3418a8ac:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418a8ae:	b141      	cbz	r1, 3418a8c2 <__swsetup_r+0x4a>
3418a8b0:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418a8b4:	4299      	cmp	r1, r3
3418a8b6:	d002      	beq.n	3418a8be <__swsetup_r+0x46>
3418a8b8:	4628      	mov	r0, r5
3418a8ba:	f000 fea3 	bl	3418b604 <_free_r>
3418a8be:	2300      	movs	r3, #0
3418a8c0:	6363      	str	r3, [r4, #52]	@ 0x34
3418a8c2:	2200      	movs	r2, #0
3418a8c4:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a8c8:	6062      	str	r2, [r4, #4]
3418a8ca:	f023 0324 	bic.w	r3, r3, #36	@ 0x24
3418a8ce:	6922      	ldr	r2, [r4, #16]
3418a8d0:	6022      	str	r2, [r4, #0]
3418a8d2:	f043 0308 	orr.w	r3, r3, #8
3418a8d6:	81a3      	strh	r3, [r4, #12]
3418a8d8:	6922      	ldr	r2, [r4, #16]
3418a8da:	b93a      	cbnz	r2, 3418a8ec <__swsetup_r+0x74>
3418a8dc:	059a      	lsls	r2, r3, #22
3418a8de:	d501      	bpl.n	3418a8e4 <__swsetup_r+0x6c>
3418a8e0:	0618      	lsls	r0, r3, #24
3418a8e2:	d503      	bpl.n	3418a8ec <__swsetup_r+0x74>
3418a8e4:	4621      	mov	r1, r4
3418a8e6:	4628      	mov	r0, r5
3418a8e8:	f001 fd22 	bl	3418c330 <__smakebuf_r>
3418a8ec:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a8f0:	f013 0201 	ands.w	r2, r3, #1
3418a8f4:	d00a      	beq.n	3418a90c <__swsetup_r+0x94>
3418a8f6:	2200      	movs	r2, #0
3418a8f8:	60a2      	str	r2, [r4, #8]
3418a8fa:	6962      	ldr	r2, [r4, #20]
3418a8fc:	4252      	negs	r2, r2
3418a8fe:	61a2      	str	r2, [r4, #24]
3418a900:	6922      	ldr	r2, [r4, #16]
3418a902:	b942      	cbnz	r2, 3418a916 <__swsetup_r+0x9e>
3418a904:	f013 0080 	ands.w	r0, r3, #128	@ 0x80
3418a908:	d1c8      	bne.n	3418a89c <__swsetup_r+0x24>
3418a90a:	bd38      	pop	{r3, r4, r5, pc}
3418a90c:	0799      	lsls	r1, r3, #30
3418a90e:	bf58      	it	pl
3418a910:	6962      	ldrpl	r2, [r4, #20]
3418a912:	60a2      	str	r2, [r4, #8]
3418a914:	e7f4      	b.n	3418a900 <__swsetup_r+0x88>
3418a916:	2000      	movs	r0, #0
3418a918:	e7f7      	b.n	3418a90a <__swsetup_r+0x92>
3418a91a:	bf00      	nop
3418a91c:	341c3820 	.word	0x341c3820

3418a920 <memset>:
3418a920:	4402      	add	r2, r0
3418a922:	4603      	mov	r3, r0
3418a924:	4293      	cmp	r3, r2
3418a926:	d100      	bne.n	3418a92a <memset+0xa>
3418a928:	4770      	bx	lr
3418a92a:	f803 1b01 	strb.w	r1, [r3], #1
3418a92e:	e7f9      	b.n	3418a924 <memset+0x4>

3418a930 <_localeconv_r>:
3418a930:	4800      	ldr	r0, [pc, #0]	@ (3418a934 <_localeconv_r+0x4>)
3418a932:	4770      	bx	lr
3418a934:	341c3960 	.word	0x341c3960

3418a938 <_close_r>:
3418a938:	b538      	push	{r3, r4, r5, lr}
3418a93a:	2300      	movs	r3, #0
3418a93c:	4d05      	ldr	r5, [pc, #20]	@ (3418a954 <_close_r+0x1c>)
3418a93e:	4604      	mov	r4, r0
3418a940:	4608      	mov	r0, r1
3418a942:	602b      	str	r3, [r5, #0]
3418a944:	f7fd fffa 	bl	3418893c <_close>
3418a948:	1c43      	adds	r3, r0, #1
3418a94a:	d102      	bne.n	3418a952 <_close_r+0x1a>
3418a94c:	682b      	ldr	r3, [r5, #0]
3418a94e:	b103      	cbz	r3, 3418a952 <_close_r+0x1a>
3418a950:	6023      	str	r3, [r4, #0]
3418a952:	bd38      	pop	{r3, r4, r5, pc}
3418a954:	341ca834 	.word	0x341ca834

3418a958 <_lseek_r>:
3418a958:	b538      	push	{r3, r4, r5, lr}
3418a95a:	4604      	mov	r4, r0
3418a95c:	4d06      	ldr	r5, [pc, #24]	@ (3418a978 <_lseek_r+0x20>)
3418a95e:	4608      	mov	r0, r1
3418a960:	4611      	mov	r1, r2
3418a962:	2200      	movs	r2, #0
3418a964:	602a      	str	r2, [r5, #0]
3418a966:	461a      	mov	r2, r3
3418a968:	f7fd fff4 	bl	34188954 <_lseek>
3418a96c:	1c43      	adds	r3, r0, #1
3418a96e:	d102      	bne.n	3418a976 <_lseek_r+0x1e>
3418a970:	682b      	ldr	r3, [r5, #0]
3418a972:	b103      	cbz	r3, 3418a976 <_lseek_r+0x1e>
3418a974:	6023      	str	r3, [r4, #0]
3418a976:	bd38      	pop	{r3, r4, r5, pc}
3418a978:	341ca834 	.word	0x341ca834

3418a97c <_read_r>:
3418a97c:	b538      	push	{r3, r4, r5, lr}
3418a97e:	4604      	mov	r4, r0
3418a980:	4d06      	ldr	r5, [pc, #24]	@ (3418a99c <_read_r+0x20>)
3418a982:	4608      	mov	r0, r1
3418a984:	4611      	mov	r1, r2
3418a986:	2200      	movs	r2, #0
3418a988:	602a      	str	r2, [r5, #0]
3418a98a:	461a      	mov	r2, r3
3418a98c:	f7fd ffba 	bl	34188904 <_read>
3418a990:	1c43      	adds	r3, r0, #1
3418a992:	d102      	bne.n	3418a99a <_read_r+0x1e>
3418a994:	682b      	ldr	r3, [r5, #0]
3418a996:	b103      	cbz	r3, 3418a99a <_read_r+0x1e>
3418a998:	6023      	str	r3, [r4, #0]
3418a99a:	bd38      	pop	{r3, r4, r5, pc}
3418a99c:	341ca834 	.word	0x341ca834

3418a9a0 <_write_r>:
3418a9a0:	b538      	push	{r3, r4, r5, lr}
3418a9a2:	4604      	mov	r4, r0
3418a9a4:	4d06      	ldr	r5, [pc, #24]	@ (3418a9c0 <_write_r+0x20>)
3418a9a6:	4608      	mov	r0, r1
3418a9a8:	4611      	mov	r1, r2
3418a9aa:	2200      	movs	r2, #0
3418a9ac:	602a      	str	r2, [r5, #0]
3418a9ae:	461a      	mov	r2, r3
3418a9b0:	f7fd ffb6 	bl	34188920 <_write>
3418a9b4:	1c43      	adds	r3, r0, #1
3418a9b6:	d102      	bne.n	3418a9be <_write_r+0x1e>
3418a9b8:	682b      	ldr	r3, [r5, #0]
3418a9ba:	b103      	cbz	r3, 3418a9be <_write_r+0x1e>
3418a9bc:	6023      	str	r3, [r4, #0]
3418a9be:	bd38      	pop	{r3, r4, r5, pc}
3418a9c0:	341ca834 	.word	0x341ca834

3418a9c4 <__errno>:
3418a9c4:	4b01      	ldr	r3, [pc, #4]	@ (3418a9cc <__errno+0x8>)
3418a9c6:	6818      	ldr	r0, [r3, #0]
3418a9c8:	4770      	bx	lr
3418a9ca:	bf00      	nop
3418a9cc:	341c3820 	.word	0x341c3820

3418a9d0 <__libc_init_array>:
3418a9d0:	b570      	push	{r4, r5, r6, lr}
3418a9d2:	4b0d      	ldr	r3, [pc, #52]	@ (3418aa08 <__libc_init_array+0x38>)
3418a9d4:	2600      	movs	r6, #0
3418a9d6:	4d0d      	ldr	r5, [pc, #52]	@ (3418aa0c <__libc_init_array+0x3c>)
3418a9d8:	1b5b      	subs	r3, r3, r5
3418a9da:	109c      	asrs	r4, r3, #2
3418a9dc:	42a6      	cmp	r6, r4
3418a9de:	d109      	bne.n	3418a9f4 <__libc_init_array+0x24>
3418a9e0:	4d0b      	ldr	r5, [pc, #44]	@ (3418aa10 <__libc_init_array+0x40>)
3418a9e2:	f001 fdc1 	bl	3418c568 <_init>
3418a9e6:	4b0b      	ldr	r3, [pc, #44]	@ (3418aa14 <__libc_init_array+0x44>)
3418a9e8:	2600      	movs	r6, #0
3418a9ea:	1b5b      	subs	r3, r3, r5
3418a9ec:	109c      	asrs	r4, r3, #2
3418a9ee:	42a6      	cmp	r6, r4
3418a9f0:	d105      	bne.n	3418a9fe <__libc_init_array+0x2e>
3418a9f2:	bd70      	pop	{r4, r5, r6, pc}
3418a9f4:	f855 3b04 	ldr.w	r3, [r5], #4
3418a9f8:	3601      	adds	r6, #1
3418a9fa:	4798      	blx	r3
3418a9fc:	e7ee      	b.n	3418a9dc <__libc_init_array+0xc>
3418a9fe:	f855 3b04 	ldr.w	r3, [r5], #4
3418aa02:	3601      	adds	r6, #1
3418aa04:	4798      	blx	r3
3418aa06:	e7f2      	b.n	3418a9ee <__libc_init_array+0x1e>
3418aa08:	3418f2fc 	.word	0x3418f2fc
3418aa0c:	3418f2fc 	.word	0x3418f2fc
3418aa10:	3418f2fc 	.word	0x3418f2fc
3418aa14:	3418f300 	.word	0x3418f300

3418aa18 <__retarget_lock_init_recursive>:
3418aa18:	4770      	bx	lr

3418aa1a <__retarget_lock_acquire_recursive>:
3418aa1a:	4770      	bx	lr

3418aa1c <__retarget_lock_release_recursive>:
3418aa1c:	4770      	bx	lr

3418aa1e <memchr>:
3418aa1e:	b2c9      	uxtb	r1, r1
3418aa20:	4603      	mov	r3, r0
3418aa22:	4402      	add	r2, r0
3418aa24:	b510      	push	{r4, lr}
3418aa26:	4293      	cmp	r3, r2
3418aa28:	4618      	mov	r0, r3
3418aa2a:	d101      	bne.n	3418aa30 <memchr+0x12>
3418aa2c:	2000      	movs	r0, #0
3418aa2e:	e003      	b.n	3418aa38 <memchr+0x1a>
3418aa30:	7804      	ldrb	r4, [r0, #0]
3418aa32:	3301      	adds	r3, #1
3418aa34:	428c      	cmp	r4, r1
3418aa36:	d1f6      	bne.n	3418aa26 <memchr+0x8>
3418aa38:	bd10      	pop	{r4, pc}

3418aa3a <memcpy>:
3418aa3a:	440a      	add	r2, r1
3418aa3c:	1e43      	subs	r3, r0, #1
3418aa3e:	4291      	cmp	r1, r2
3418aa40:	d100      	bne.n	3418aa44 <memcpy+0xa>
3418aa42:	4770      	bx	lr
3418aa44:	b510      	push	{r4, lr}
3418aa46:	f811 4b01 	ldrb.w	r4, [r1], #1
3418aa4a:	4291      	cmp	r1, r2
3418aa4c:	f803 4f01 	strb.w	r4, [r3, #1]!
3418aa50:	d1f9      	bne.n	3418aa46 <memcpy+0xc>
3418aa52:	bd10      	pop	{r4, pc}

3418aa54 <quorem>:
3418aa54:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418aa58:	6903      	ldr	r3, [r0, #16]
3418aa5a:	4607      	mov	r7, r0
3418aa5c:	690c      	ldr	r4, [r1, #16]
3418aa5e:	42a3      	cmp	r3, r4
3418aa60:	f2c0 8083 	blt.w	3418ab6a <quorem+0x116>
3418aa64:	3c01      	subs	r4, #1
3418aa66:	f100 0514 	add.w	r5, r0, #20
3418aa6a:	f101 0814 	add.w	r8, r1, #20
3418aa6e:	00a3      	lsls	r3, r4, #2
3418aa70:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
3418aa74:	eb08 0984 	add.w	r9, r8, r4, lsl #2
3418aa78:	9300      	str	r3, [sp, #0]
3418aa7a:	eb05 0384 	add.w	r3, r5, r4, lsl #2
3418aa7e:	9301      	str	r3, [sp, #4]
3418aa80:	f858 3024 	ldr.w	r3, [r8, r4, lsl #2]
3418aa84:	3301      	adds	r3, #1
3418aa86:	429a      	cmp	r2, r3
3418aa88:	fbb2 f6f3 	udiv	r6, r2, r3
3418aa8c:	d331      	bcc.n	3418aaf2 <quorem+0x9e>
3418aa8e:	f04f 0a00 	mov.w	sl, #0
3418aa92:	46c4      	mov	ip, r8
3418aa94:	46ae      	mov	lr, r5
3418aa96:	46d3      	mov	fp, sl
3418aa98:	f85c 3b04 	ldr.w	r3, [ip], #4
3418aa9c:	b298      	uxth	r0, r3
3418aa9e:	45e1      	cmp	r9, ip
3418aaa0:	ea4f 4313 	mov.w	r3, r3, lsr #16
3418aaa4:	fb06 a000 	mla	r0, r6, r0, sl
3418aaa8:	ea4f 4210 	mov.w	r2, r0, lsr #16
3418aaac:	b280      	uxth	r0, r0
3418aaae:	fb06 2303 	mla	r3, r6, r3, r2
3418aab2:	f8de 2000 	ldr.w	r2, [lr]
3418aab6:	b292      	uxth	r2, r2
3418aab8:	ea4f 4a13 	mov.w	sl, r3, lsr #16
3418aabc:	eba2 0200 	sub.w	r2, r2, r0
3418aac0:	b29b      	uxth	r3, r3
3418aac2:	f8de 0000 	ldr.w	r0, [lr]
3418aac6:	445a      	add	r2, fp
3418aac8:	ebc3 4322 	rsb	r3, r3, r2, asr #16
3418aacc:	b292      	uxth	r2, r2
3418aace:	eb03 4310 	add.w	r3, r3, r0, lsr #16
3418aad2:	ea42 4203 	orr.w	r2, r2, r3, lsl #16
3418aad6:	ea4f 4b23 	mov.w	fp, r3, asr #16
3418aada:	f84e 2b04 	str.w	r2, [lr], #4
3418aade:	d2db      	bcs.n	3418aa98 <quorem+0x44>
3418aae0:	9b00      	ldr	r3, [sp, #0]
3418aae2:	58eb      	ldr	r3, [r5, r3]
3418aae4:	b92b      	cbnz	r3, 3418aaf2 <quorem+0x9e>
3418aae6:	9b01      	ldr	r3, [sp, #4]
3418aae8:	3b04      	subs	r3, #4
3418aaea:	429d      	cmp	r5, r3
3418aaec:	461a      	mov	r2, r3
3418aaee:	d330      	bcc.n	3418ab52 <quorem+0xfe>
3418aaf0:	613c      	str	r4, [r7, #16]
3418aaf2:	4638      	mov	r0, r7
3418aaf4:	f001 f902 	bl	3418bcfc <__mcmp>
3418aaf8:	2800      	cmp	r0, #0
3418aafa:	db26      	blt.n	3418ab4a <quorem+0xf6>
3418aafc:	4629      	mov	r1, r5
3418aafe:	2000      	movs	r0, #0
3418ab00:	f858 2b04 	ldr.w	r2, [r8], #4
3418ab04:	f8d1 c000 	ldr.w	ip, [r1]
3418ab08:	fa1f fe82 	uxth.w	lr, r2
3418ab0c:	45c1      	cmp	r9, r8
3418ab0e:	fa1f f38c 	uxth.w	r3, ip
3418ab12:	ea4f 4212 	mov.w	r2, r2, lsr #16
3418ab16:	eba3 030e 	sub.w	r3, r3, lr
3418ab1a:	4403      	add	r3, r0
3418ab1c:	ebc2 4223 	rsb	r2, r2, r3, asr #16
3418ab20:	b29b      	uxth	r3, r3
3418ab22:	eb02 421c 	add.w	r2, r2, ip, lsr #16
3418ab26:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
3418ab2a:	ea4f 4022 	mov.w	r0, r2, asr #16
3418ab2e:	f841 3b04 	str.w	r3, [r1], #4
3418ab32:	d2e5      	bcs.n	3418ab00 <quorem+0xac>
3418ab34:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
3418ab38:	eb05 0384 	add.w	r3, r5, r4, lsl #2
3418ab3c:	b922      	cbnz	r2, 3418ab48 <quorem+0xf4>
3418ab3e:	3b04      	subs	r3, #4
3418ab40:	429d      	cmp	r5, r3
3418ab42:	461a      	mov	r2, r3
3418ab44:	d30b      	bcc.n	3418ab5e <quorem+0x10a>
3418ab46:	613c      	str	r4, [r7, #16]
3418ab48:	3601      	adds	r6, #1
3418ab4a:	4630      	mov	r0, r6
3418ab4c:	b003      	add	sp, #12
3418ab4e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418ab52:	6812      	ldr	r2, [r2, #0]
3418ab54:	3b04      	subs	r3, #4
3418ab56:	2a00      	cmp	r2, #0
3418ab58:	d1ca      	bne.n	3418aaf0 <quorem+0x9c>
3418ab5a:	3c01      	subs	r4, #1
3418ab5c:	e7c5      	b.n	3418aaea <quorem+0x96>
3418ab5e:	6812      	ldr	r2, [r2, #0]
3418ab60:	3b04      	subs	r3, #4
3418ab62:	2a00      	cmp	r2, #0
3418ab64:	d1ef      	bne.n	3418ab46 <quorem+0xf2>
3418ab66:	3c01      	subs	r4, #1
3418ab68:	e7ea      	b.n	3418ab40 <quorem+0xec>
3418ab6a:	2000      	movs	r0, #0
3418ab6c:	e7ee      	b.n	3418ab4c <quorem+0xf8>
	...

3418ab70 <_dtoa_r>:
3418ab70:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418ab74:	ed2d 8b02 	vpush	{d8}
3418ab78:	b091      	sub	sp, #68	@ 0x44
3418ab7a:	4681      	mov	r9, r0
3418ab7c:	9207      	str	r2, [sp, #28]
3418ab7e:	69c2      	ldr	r2, [r0, #28]
3418ab80:	9e1c      	ldr	r6, [sp, #112]	@ 0x70
3418ab82:	9105      	str	r1, [sp, #20]
3418ab84:	930d      	str	r3, [sp, #52]	@ 0x34
3418ab86:	ec55 4b10 	vmov	r4, r5, d0
3418ab8a:	ed8d 0b08 	vstr	d0, [sp, #32]
3418ab8e:	b982      	cbnz	r2, 3418abb2 <_dtoa_r+0x42>
3418ab90:	2010      	movs	r0, #16
3418ab92:	f000 fd81 	bl	3418b698 <malloc>
3418ab96:	4602      	mov	r2, r0
3418ab98:	f8c9 001c 	str.w	r0, [r9, #28]
3418ab9c:	b920      	cbnz	r0, 3418aba8 <_dtoa_r+0x38>
3418ab9e:	4b9e      	ldr	r3, [pc, #632]	@ (3418ae18 <_dtoa_r+0x2a8>)
3418aba0:	21ef      	movs	r1, #239	@ 0xef
3418aba2:	489e      	ldr	r0, [pc, #632]	@ (3418ae1c <_dtoa_r+0x2ac>)
3418aba4:	f001 fc30 	bl	3418c408 <__assert_func>
3418aba8:	2300      	movs	r3, #0
3418abaa:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418abae:	6003      	str	r3, [r0, #0]
3418abb0:	60c3      	str	r3, [r0, #12]
3418abb2:	6811      	ldr	r1, [r2, #0]
3418abb4:	b159      	cbz	r1, 3418abce <_dtoa_r+0x5e>
3418abb6:	6852      	ldr	r2, [r2, #4]
3418abb8:	2301      	movs	r3, #1
3418abba:	4648      	mov	r0, r9
3418abbc:	4093      	lsls	r3, r2
3418abbe:	604a      	str	r2, [r1, #4]
3418abc0:	608b      	str	r3, [r1, #8]
3418abc2:	f000 fe5d 	bl	3418b880 <_Bfree>
3418abc6:	f8d9 301c 	ldr.w	r3, [r9, #28]
3418abca:	2200      	movs	r2, #0
3418abcc:	601a      	str	r2, [r3, #0]
3418abce:	1e2f      	subs	r7, r5, #0
3418abd0:	bfb7      	itett	lt
3418abd2:	2301      	movlt	r3, #1
3418abd4:	2300      	movge	r3, #0
3418abd6:	f027 4700 	biclt.w	r7, r7, #2147483648	@ 0x80000000
3418abda:	6033      	strlt	r3, [r6, #0]
3418abdc:	bfa8      	it	ge
3418abde:	6033      	strge	r3, [r6, #0]
3418abe0:	4b8f      	ldr	r3, [pc, #572]	@ (3418ae20 <_dtoa_r+0x2b0>)
3418abe2:	bfb8      	it	lt
3418abe4:	9709      	strlt	r7, [sp, #36]	@ 0x24
3418abe6:	43bb      	bics	r3, r7
3418abe8:	d110      	bne.n	3418ac0c <_dtoa_r+0x9c>
3418abea:	f3c7 0713 	ubfx	r7, r7, #0, #20
3418abee:	f242 730f 	movw	r3, #9999	@ 0x270f
3418abf2:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418abf4:	4327      	orrs	r7, r4
3418abf6:	6013      	str	r3, [r2, #0]
3418abf8:	f000 84d3 	beq.w	3418b5a2 <_dtoa_r+0xa32>
3418abfc:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418abfe:	4f89      	ldr	r7, [pc, #548]	@ (3418ae24 <_dtoa_r+0x2b4>)
3418ac00:	2b00      	cmp	r3, #0
3418ac02:	f000 84d5 	beq.w	3418b5b0 <_dtoa_r+0xa40>
3418ac06:	1cfb      	adds	r3, r7, #3
3418ac08:	f000 bcd0 	b.w	3418b5ac <_dtoa_r+0xa3c>
3418ac0c:	ed9d 8b08 	vldr	d8, [sp, #32]
3418ac10:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418ac14:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418ac18:	d10a      	bne.n	3418ac30 <_dtoa_r+0xc0>
3418ac1a:	2301      	movs	r3, #1
3418ac1c:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418ac1e:	6013      	str	r3, [r2, #0]
3418ac20:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418ac22:	b113      	cbz	r3, 3418ac2a <_dtoa_r+0xba>
3418ac24:	4b80      	ldr	r3, [pc, #512]	@ (3418ae28 <_dtoa_r+0x2b8>)
3418ac26:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418ac28:	6013      	str	r3, [r2, #0]
3418ac2a:	4f80      	ldr	r7, [pc, #512]	@ (3418ae2c <_dtoa_r+0x2bc>)
3418ac2c:	f000 bcc0 	b.w	3418b5b0 <_dtoa_r+0xa40>
3418ac30:	aa0e      	add	r2, sp, #56	@ 0x38
3418ac32:	eeb0 0b48 	vmov.f64	d0, d8
3418ac36:	a90f      	add	r1, sp, #60	@ 0x3c
3418ac38:	4648      	mov	r0, r9
3418ac3a:	f001 f917 	bl	3418be6c <__d2b>
3418ac3e:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418ac40:	0d3b      	lsrs	r3, r7, #20
3418ac42:	9001      	str	r0, [sp, #4]
3418ac44:	d046      	beq.n	3418acd4 <_dtoa_r+0x164>
3418ac46:	ee18 1a90 	vmov	r1, s17
3418ac4a:	eeb0 7b48 	vmov.f64	d7, d8
3418ac4e:	f2a3 33ff 	subw	r3, r3, #1023	@ 0x3ff
3418ac52:	2000      	movs	r0, #0
3418ac54:	f3c1 0113 	ubfx	r1, r1, #0, #20
3418ac58:	f041 517f 	orr.w	r1, r1, #1069547520	@ 0x3fc00000
3418ac5c:	f441 1140 	orr.w	r1, r1, #3145728	@ 0x300000
3418ac60:	eeb7 6b08 	vmov.f64	d6, #120	@ 0x3fc00000  1.5
3418ac64:	ee07 1a90 	vmov	s15, r1
3418ac68:	900b      	str	r0, [sp, #44]	@ 0x2c
3418ac6a:	ee37 7b46 	vsub.f64	d7, d7, d6
3418ac6e:	ed9f 5b64 	vldr	d5, [pc, #400]	@ 3418ae00 <_dtoa_r+0x290>
3418ac72:	ed9f 6b65 	vldr	d6, [pc, #404]	@ 3418ae08 <_dtoa_r+0x298>
3418ac76:	eea7 6b05 	vfma.f64	d6, d7, d5
3418ac7a:	ee07 3a90 	vmov	s15, r3
3418ac7e:	eeb8 4be7 	vcvt.f64.s32	d4, s15
3418ac82:	ed9f 5b63 	vldr	d5, [pc, #396]	@ 3418ae10 <_dtoa_r+0x2a0>
3418ac86:	eeb0 7b46 	vmov.f64	d7, d6
3418ac8a:	eea4 7b05 	vfma.f64	d7, d4, d5
3418ac8e:	eeb5 7bc0 	vcmpe.f64	d7, #0.0
3418ac92:	eefd 6bc7 	vcvt.s32.f64	s13, d7
3418ac96:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418ac9a:	ee16 8a90 	vmov	r8, s13
3418ac9e:	d508      	bpl.n	3418acb2 <_dtoa_r+0x142>
3418aca0:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418aca4:	eeb4 6b47 	vcmp.f64	d6, d7
3418aca8:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418acac:	bf18      	it	ne
3418acae:	f108 38ff 	addne.w	r8, r8, #4294967295	@ 0xffffffff
3418acb2:	f1b8 0f16 	cmp.w	r8, #22
3418acb6:	d82d      	bhi.n	3418ad14 <_dtoa_r+0x1a4>
3418acb8:	495d      	ldr	r1, [pc, #372]	@ (3418ae30 <_dtoa_r+0x2c0>)
3418acba:	eb01 01c8 	add.w	r1, r1, r8, lsl #3
3418acbe:	ed91 7b00 	vldr	d7, [r1]
3418acc2:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418acc6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418acca:	d501      	bpl.n	3418acd0 <_dtoa_r+0x160>
3418accc:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
3418acd0:	2100      	movs	r1, #0
3418acd2:	e020      	b.n	3418ad16 <_dtoa_r+0x1a6>
3418acd4:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418acd6:	2001      	movs	r0, #1
3418acd8:	4413      	add	r3, r2
3418acda:	f203 4132 	addw	r1, r3, #1074	@ 0x432
3418acde:	2920      	cmp	r1, #32
3418ace0:	bfc9      	itett	gt
3418ace2:	f1c1 0140 	rsbgt	r1, r1, #64	@ 0x40
3418ace6:	f1c1 0120 	rsble	r1, r1, #32
3418acea:	408f      	lslgt	r7, r1
3418acec:	f203 4112 	addwgt	r1, r3, #1042	@ 0x412
3418acf0:	bfd8      	it	le
3418acf2:	fa04 f101 	lslle.w	r1, r4, r1
3418acf6:	f103 33ff 	add.w	r3, r3, #4294967295	@ 0xffffffff
3418acfa:	bfc4      	itt	gt
3418acfc:	fa24 f101 	lsrgt.w	r1, r4, r1
3418ad00:	4339      	orrgt	r1, r7
3418ad02:	ee07 1a90 	vmov	s15, r1
3418ad06:	eeb8 7b67 	vcvt.f64.u32	d7, s15
3418ad0a:	ee17 1a90 	vmov	r1, s15
3418ad0e:	f1a1 71f8 	sub.w	r1, r1, #32505856	@ 0x1f00000
3418ad12:	e7a5      	b.n	3418ac60 <_dtoa_r+0xf0>
3418ad14:	2101      	movs	r1, #1
3418ad16:	1ad2      	subs	r2, r2, r3
3418ad18:	910c      	str	r1, [sp, #48]	@ 0x30
3418ad1a:	1e53      	subs	r3, r2, #1
3418ad1c:	9304      	str	r3, [sp, #16]
3418ad1e:	bf49      	itett	mi
3418ad20:	f1c2 0301 	rsbmi	r3, r2, #1
3418ad24:	2300      	movpl	r3, #0
3418ad26:	9302      	strmi	r3, [sp, #8]
3418ad28:	2300      	movmi	r3, #0
3418ad2a:	bf54      	ite	pl
3418ad2c:	9302      	strpl	r3, [sp, #8]
3418ad2e:	9304      	strmi	r3, [sp, #16]
3418ad30:	f1b8 0f00 	cmp.w	r8, #0
3418ad34:	db16      	blt.n	3418ad64 <_dtoa_r+0x1f4>
3418ad36:	9b04      	ldr	r3, [sp, #16]
3418ad38:	f8cd 8028 	str.w	r8, [sp, #40]	@ 0x28
3418ad3c:	4443      	add	r3, r8
3418ad3e:	9304      	str	r3, [sp, #16]
3418ad40:	2300      	movs	r3, #0
3418ad42:	9a05      	ldr	r2, [sp, #20]
3418ad44:	2a09      	cmp	r2, #9
3418ad46:	d843      	bhi.n	3418add0 <_dtoa_r+0x260>
3418ad48:	2a05      	cmp	r2, #5
3418ad4a:	bfc5      	ittet	gt
3418ad4c:	3a04      	subgt	r2, #4
3418ad4e:	2400      	movgt	r4, #0
3418ad50:	2401      	movle	r4, #1
3418ad52:	9205      	strgt	r2, [sp, #20]
3418ad54:	9a05      	ldr	r2, [sp, #20]
3418ad56:	3a02      	subs	r2, #2
3418ad58:	2a03      	cmp	r2, #3
3418ad5a:	d844      	bhi.n	3418ade6 <_dtoa_r+0x276>
3418ad5c:	e8df f002 	tbb	[pc, r2]
3418ad60:	0b173634 	.word	0x0b173634
3418ad64:	9b02      	ldr	r3, [sp, #8]
3418ad66:	2200      	movs	r2, #0
3418ad68:	eba3 0308 	sub.w	r3, r3, r8
3418ad6c:	920a      	str	r2, [sp, #40]	@ 0x28
3418ad6e:	9302      	str	r3, [sp, #8]
3418ad70:	f1c8 0300 	rsb	r3, r8, #0
3418ad74:	e7e5      	b.n	3418ad42 <_dtoa_r+0x1d2>
3418ad76:	2201      	movs	r2, #1
3418ad78:	9206      	str	r2, [sp, #24]
3418ad7a:	9a07      	ldr	r2, [sp, #28]
3418ad7c:	eb08 0b02 	add.w	fp, r8, r2
3418ad80:	f10b 0a01 	add.w	sl, fp, #1
3418ad84:	4652      	mov	r2, sl
3418ad86:	2a01      	cmp	r2, #1
3418ad88:	bfb8      	it	lt
3418ad8a:	2201      	movlt	r2, #1
3418ad8c:	e006      	b.n	3418ad9c <_dtoa_r+0x22c>
3418ad8e:	2201      	movs	r2, #1
3418ad90:	9206      	str	r2, [sp, #24]
3418ad92:	9a07      	ldr	r2, [sp, #28]
3418ad94:	2a00      	cmp	r2, #0
3418ad96:	dd29      	ble.n	3418adec <_dtoa_r+0x27c>
3418ad98:	4693      	mov	fp, r2
3418ad9a:	4692      	mov	sl, r2
3418ad9c:	f8d9 501c 	ldr.w	r5, [r9, #28]
3418ada0:	2100      	movs	r1, #0
3418ada2:	2004      	movs	r0, #4
3418ada4:	f100 0614 	add.w	r6, r0, #20
3418ada8:	4296      	cmp	r6, r2
3418adaa:	d926      	bls.n	3418adfa <_dtoa_r+0x28a>
3418adac:	4648      	mov	r0, r9
3418adae:	6069      	str	r1, [r5, #4]
3418adb0:	9303      	str	r3, [sp, #12]
3418adb2:	f000 fd27 	bl	3418b804 <_Balloc>
3418adb6:	9b03      	ldr	r3, [sp, #12]
3418adb8:	4607      	mov	r7, r0
3418adba:	2800      	cmp	r0, #0
3418adbc:	d13c      	bne.n	3418ae38 <_dtoa_r+0x2c8>
3418adbe:	4b1d      	ldr	r3, [pc, #116]	@ (3418ae34 <_dtoa_r+0x2c4>)
3418adc0:	4602      	mov	r2, r0
3418adc2:	f240 11af 	movw	r1, #431	@ 0x1af
3418adc6:	e6ec      	b.n	3418aba2 <_dtoa_r+0x32>
3418adc8:	2200      	movs	r2, #0
3418adca:	e7e1      	b.n	3418ad90 <_dtoa_r+0x220>
3418adcc:	2200      	movs	r2, #0
3418adce:	e7d3      	b.n	3418ad78 <_dtoa_r+0x208>
3418add0:	2401      	movs	r4, #1
3418add2:	2200      	movs	r2, #0
3418add4:	e9cd 2405 	strd	r2, r4, [sp, #20]
3418add8:	f04f 3bff 	mov.w	fp, #4294967295	@ 0xffffffff
3418addc:	2100      	movs	r1, #0
3418adde:	2212      	movs	r2, #18
3418ade0:	46da      	mov	sl, fp
3418ade2:	9107      	str	r1, [sp, #28]
3418ade4:	e7da      	b.n	3418ad9c <_dtoa_r+0x22c>
3418ade6:	2201      	movs	r2, #1
3418ade8:	9206      	str	r2, [sp, #24]
3418adea:	e7f5      	b.n	3418add8 <_dtoa_r+0x268>
3418adec:	f04f 0b01 	mov.w	fp, #1
3418adf0:	46da      	mov	sl, fp
3418adf2:	465a      	mov	r2, fp
3418adf4:	f8cd b01c 	str.w	fp, [sp, #28]
3418adf8:	e7d0      	b.n	3418ad9c <_dtoa_r+0x22c>
3418adfa:	3101      	adds	r1, #1
3418adfc:	0040      	lsls	r0, r0, #1
3418adfe:	e7d1      	b.n	3418ada4 <_dtoa_r+0x234>
3418ae00:	636f4361 	.word	0x636f4361
3418ae04:	3fd287a7 	.word	0x3fd287a7
3418ae08:	8b60c8b3 	.word	0x8b60c8b3
3418ae0c:	3fc68a28 	.word	0x3fc68a28
3418ae10:	509f79fb 	.word	0x509f79fb
3418ae14:	3fd34413 	.word	0x3fd34413
3418ae18:	3418efc1 	.word	0x3418efc1
3418ae1c:	3418efd8 	.word	0x3418efd8
3418ae20:	7ff00000 	.word	0x7ff00000
3418ae24:	3418efbd 	.word	0x3418efbd
3418ae28:	3418ef91 	.word	0x3418ef91
3418ae2c:	3418ef90 	.word	0x3418ef90
3418ae30:	3418f128 	.word	0x3418f128
3418ae34:	3418f030 	.word	0x3418f030
3418ae38:	f8d9 201c 	ldr.w	r2, [r9, #28]
3418ae3c:	f1ba 0f0e 	cmp.w	sl, #14
3418ae40:	6010      	str	r0, [r2, #0]
3418ae42:	d860      	bhi.n	3418af06 <_dtoa_r+0x396>
3418ae44:	2c00      	cmp	r4, #0
3418ae46:	d05e      	beq.n	3418af06 <_dtoa_r+0x396>
3418ae48:	f1b8 0f00 	cmp.w	r8, #0
3418ae4c:	f340 80a5 	ble.w	3418af9a <_dtoa_r+0x42a>
3418ae50:	f008 010f 	and.w	r1, r8, #15
3418ae54:	4abd      	ldr	r2, [pc, #756]	@ (3418b14c <_dtoa_r+0x5dc>)
3418ae56:	f418 7f80 	tst.w	r8, #256	@ 0x100
3418ae5a:	eb02 02c1 	add.w	r2, r2, r1, lsl #3
3418ae5e:	ea4f 1128 	mov.w	r1, r8, asr #4
3418ae62:	ed92 6b00 	vldr	d6, [r2]
3418ae66:	f000 808a 	beq.w	3418af7e <_dtoa_r+0x40e>
3418ae6a:	4ab9      	ldr	r2, [pc, #740]	@ (3418b150 <_dtoa_r+0x5e0>)
3418ae6c:	f001 010f 	and.w	r1, r1, #15
3418ae70:	ed92 7b08 	vldr	d7, [r2, #32]
3418ae74:	2203      	movs	r2, #3
3418ae76:	ee88 5b07 	vdiv.f64	d5, d8, d7
3418ae7a:	48b5      	ldr	r0, [pc, #724]	@ (3418b150 <_dtoa_r+0x5e0>)
3418ae7c:	2900      	cmp	r1, #0
3418ae7e:	f040 8082 	bne.w	3418af86 <_dtoa_r+0x416>
3418ae82:	ee85 7b06 	vdiv.f64	d7, d5, d6
3418ae86:	990c      	ldr	r1, [sp, #48]	@ 0x30
3418ae88:	2900      	cmp	r1, #0
3418ae8a:	f000 80ac 	beq.w	3418afe6 <_dtoa_r+0x476>
3418ae8e:	eeb7 6b00 	vmov.f64	d6, #112	@ 0x3f800000  1.0
3418ae92:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418ae96:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418ae9a:	f140 80a4 	bpl.w	3418afe6 <_dtoa_r+0x476>
3418ae9e:	f1ba 0f00 	cmp.w	sl, #0
3418aea2:	f000 80a0 	beq.w	3418afe6 <_dtoa_r+0x476>
3418aea6:	f1bb 0f00 	cmp.w	fp, #0
3418aeaa:	dd2c      	ble.n	3418af06 <_dtoa_r+0x396>
3418aeac:	eeb2 6b04 	vmov.f64	d6, #36	@ 0x41200000  10.0
3418aeb0:	f108 31ff 	add.w	r1, r8, #4294967295	@ 0xffffffff
3418aeb4:	3201      	adds	r2, #1
3418aeb6:	465e      	mov	r6, fp
3418aeb8:	9103      	str	r1, [sp, #12]
3418aeba:	ee27 7b06 	vmul.f64	d7, d7, d6
3418aebe:	ee06 2a90 	vmov	s13, r2
3418aec2:	eeb1 5b0c 	vmov.f64	d5, #28	@ 0x40e00000  7.0
3418aec6:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418aeca:	eea6 5b07 	vfma.f64	d5, d6, d7
3418aece:	ee15 2a90 	vmov	r2, s11
3418aed2:	ec51 0b15 	vmov	r0, r1, d5
3418aed6:	f1a2 7150 	sub.w	r1, r2, #54525952	@ 0x3400000
3418aeda:	ec41 0b16 	vmov	d6, r0, r1
3418aede:	2e00      	cmp	r6, #0
3418aee0:	f040 8085 	bne.w	3418afee <_dtoa_r+0x47e>
3418aee4:	eeb1 5b04 	vmov.f64	d5, #20	@ 0x40a00000  5.0
3418aee8:	ee37 7b45 	vsub.f64	d7, d7, d5
3418aeec:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418aef0:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418aef4:	f300 8263 	bgt.w	3418b3be <_dtoa_r+0x84e>
3418aef8:	eeb1 6b46 	vneg.f64	d6, d6
3418aefc:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418af00:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418af04:	d41f      	bmi.n	3418af46 <_dtoa_r+0x3d6>
3418af06:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
3418af08:	2a00      	cmp	r2, #0
3418af0a:	f2c0 8123 	blt.w	3418b154 <_dtoa_r+0x5e4>
3418af0e:	f1b8 0f0e 	cmp.w	r8, #14
3418af12:	f300 811f 	bgt.w	3418b154 <_dtoa_r+0x5e4>
3418af16:	4b8d      	ldr	r3, [pc, #564]	@ (3418b14c <_dtoa_r+0x5dc>)
3418af18:	eb03 03c8 	add.w	r3, r3, r8, lsl #3
3418af1c:	ed93 7b00 	vldr	d7, [r3]
3418af20:	9b07      	ldr	r3, [sp, #28]
3418af22:	2b00      	cmp	r3, #0
3418af24:	f280 80c5 	bge.w	3418b0b2 <_dtoa_r+0x542>
3418af28:	f1ba 0f00 	cmp.w	sl, #0
3418af2c:	f300 80c1 	bgt.w	3418b0b2 <_dtoa_r+0x542>
3418af30:	d109      	bne.n	3418af46 <_dtoa_r+0x3d6>
3418af32:	eeb1 6b04 	vmov.f64	d6, #20	@ 0x40a00000  5.0
3418af36:	ee27 7b06 	vmul.f64	d7, d7, d6
3418af3a:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418af3e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418af42:	f200 8239 	bhi.w	3418b3b8 <_dtoa_r+0x848>
3418af46:	2600      	movs	r6, #0
3418af48:	4634      	mov	r4, r6
3418af4a:	9b07      	ldr	r3, [sp, #28]
3418af4c:	463d      	mov	r5, r7
3418af4e:	43db      	mvns	r3, r3
3418af50:	9303      	str	r3, [sp, #12]
3418af52:	46a0      	mov	r8, r4
3418af54:	2400      	movs	r4, #0
3418af56:	4631      	mov	r1, r6
3418af58:	4648      	mov	r0, r9
3418af5a:	f000 fc91 	bl	3418b880 <_Bfree>
3418af5e:	f1b8 0f00 	cmp.w	r8, #0
3418af62:	f000 80a0 	beq.w	3418b0a6 <_dtoa_r+0x536>
3418af66:	b12c      	cbz	r4, 3418af74 <_dtoa_r+0x404>
3418af68:	4544      	cmp	r4, r8
3418af6a:	d003      	beq.n	3418af74 <_dtoa_r+0x404>
3418af6c:	4621      	mov	r1, r4
3418af6e:	4648      	mov	r0, r9
3418af70:	f000 fc86 	bl	3418b880 <_Bfree>
3418af74:	4641      	mov	r1, r8
3418af76:	4648      	mov	r0, r9
3418af78:	f000 fc82 	bl	3418b880 <_Bfree>
3418af7c:	e093      	b.n	3418b0a6 <_dtoa_r+0x536>
3418af7e:	eeb0 5b48 	vmov.f64	d5, d8
3418af82:	2202      	movs	r2, #2
3418af84:	e779      	b.n	3418ae7a <_dtoa_r+0x30a>
3418af86:	07ce      	lsls	r6, r1, #31
3418af88:	d504      	bpl.n	3418af94 <_dtoa_r+0x424>
3418af8a:	3201      	adds	r2, #1
3418af8c:	ed90 7b00 	vldr	d7, [r0]
3418af90:	ee26 6b07 	vmul.f64	d6, d6, d7
3418af94:	1049      	asrs	r1, r1, #1
3418af96:	3008      	adds	r0, #8
3418af98:	e770      	b.n	3418ae7c <_dtoa_r+0x30c>
3418af9a:	d020      	beq.n	3418afde <_dtoa_r+0x46e>
3418af9c:	f1c8 0100 	rsb	r1, r8, #0
3418afa0:	4a6a      	ldr	r2, [pc, #424]	@ (3418b14c <_dtoa_r+0x5dc>)
3418afa2:	2400      	movs	r4, #0
3418afa4:	f001 000f 	and.w	r0, r1, #15
3418afa8:	1109      	asrs	r1, r1, #4
3418afaa:	eb02 02c0 	add.w	r2, r2, r0, lsl #3
3418afae:	4868      	ldr	r0, [pc, #416]	@ (3418b150 <_dtoa_r+0x5e0>)
3418afb0:	ed92 7b00 	vldr	d7, [r2]
3418afb4:	2202      	movs	r2, #2
3418afb6:	ee28 7b07 	vmul.f64	d7, d8, d7
3418afba:	eeb0 6b47 	vmov.f64	d6, d7
3418afbe:	b919      	cbnz	r1, 3418afc8 <_dtoa_r+0x458>
3418afc0:	2c00      	cmp	r4, #0
3418afc2:	fe07 7b06 	vseleq.f64	d7, d7, d6
3418afc6:	e75e      	b.n	3418ae86 <_dtoa_r+0x316>
3418afc8:	07cd      	lsls	r5, r1, #31
3418afca:	d505      	bpl.n	3418afd8 <_dtoa_r+0x468>
3418afcc:	3201      	adds	r2, #1
3418afce:	2401      	movs	r4, #1
3418afd0:	ed90 5b00 	vldr	d5, [r0]
3418afd4:	ee26 6b05 	vmul.f64	d6, d6, d5
3418afd8:	1049      	asrs	r1, r1, #1
3418afda:	3008      	adds	r0, #8
3418afdc:	e7ef      	b.n	3418afbe <_dtoa_r+0x44e>
3418afde:	eeb0 7b48 	vmov.f64	d7, d8
3418afe2:	2202      	movs	r2, #2
3418afe4:	e74f      	b.n	3418ae86 <_dtoa_r+0x316>
3418afe6:	4656      	mov	r6, sl
3418afe8:	f8cd 800c 	str.w	r8, [sp, #12]
3418afec:	e767      	b.n	3418aebe <_dtoa_r+0x34e>
3418afee:	4a57      	ldr	r2, [pc, #348]	@ (3418b14c <_dtoa_r+0x5dc>)
3418aff0:	19b9      	adds	r1, r7, r6
3418aff2:	eb02 02c6 	add.w	r2, r2, r6, lsl #3
3418aff6:	ed12 4b02 	vldr	d4, [r2, #-8]
3418affa:	9a06      	ldr	r2, [sp, #24]
3418affc:	b34a      	cbz	r2, 3418b052 <_dtoa_r+0x4e2>
3418affe:	eeb6 3b00 	vmov.f64	d3, #96	@ 0x3f000000  0.5
3418b002:	463d      	mov	r5, r7
3418b004:	eeb7 2b00 	vmov.f64	d2, #112	@ 0x3f800000  1.0
3418b008:	ee83 5b04 	vdiv.f64	d5, d3, d4
3418b00c:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418b010:	ee35 6b46 	vsub.f64	d6, d5, d6
3418b014:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418b018:	eeb8 5be4 	vcvt.f64.s32	d5, s9
3418b01c:	ee14 2a90 	vmov	r2, s9
3418b020:	3230      	adds	r2, #48	@ 0x30
3418b022:	ee37 7b45 	vsub.f64	d7, d7, d5
3418b026:	f805 2b01 	strb.w	r2, [r5], #1
3418b02a:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418b02e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b032:	d438      	bmi.n	3418b0a6 <_dtoa_r+0x536>
3418b034:	ee32 5b47 	vsub.f64	d5, d2, d7
3418b038:	eeb4 5bc6 	vcmpe.f64	d5, d6
3418b03c:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b040:	d46c      	bmi.n	3418b11c <_dtoa_r+0x5ac>
3418b042:	428d      	cmp	r5, r1
3418b044:	f43f af5f 	beq.w	3418af06 <_dtoa_r+0x396>
3418b048:	ee26 6b03 	vmul.f64	d6, d6, d3
3418b04c:	ee27 7b03 	vmul.f64	d7, d7, d3
3418b050:	e7e0      	b.n	3418b014 <_dtoa_r+0x4a4>
3418b052:	ee24 5b06 	vmul.f64	d5, d4, d6
3418b056:	4638      	mov	r0, r7
3418b058:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418b05c:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418b060:	ee14 2a90 	vmov	r2, s9
3418b064:	eeb8 6be4 	vcvt.f64.s32	d6, s9
3418b068:	3230      	adds	r2, #48	@ 0x30
3418b06a:	ee37 7b46 	vsub.f64	d7, d7, d6
3418b06e:	f800 2b01 	strb.w	r2, [r0], #1
3418b072:	4288      	cmp	r0, r1
3418b074:	d11a      	bne.n	3418b0ac <_dtoa_r+0x53c>
3418b076:	eeb6 6b00 	vmov.f64	d6, #96	@ 0x3f000000  0.5
3418b07a:	19bd      	adds	r5, r7, r6
3418b07c:	ee35 4b06 	vadd.f64	d4, d5, d6
3418b080:	eeb4 7bc4 	vcmpe.f64	d7, d4
3418b084:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b088:	dc48      	bgt.n	3418b11c <_dtoa_r+0x5ac>
3418b08a:	ee36 6b45 	vsub.f64	d6, d6, d5
3418b08e:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418b092:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b096:	f57f af36 	bpl.w	3418af06 <_dtoa_r+0x396>
3418b09a:	462b      	mov	r3, r5
3418b09c:	f815 2d01 	ldrb.w	r2, [r5, #-1]!
3418b0a0:	2a30      	cmp	r2, #48	@ 0x30
3418b0a2:	d0fa      	beq.n	3418b09a <_dtoa_r+0x52a>
3418b0a4:	461d      	mov	r5, r3
3418b0a6:	f8dd 800c 	ldr.w	r8, [sp, #12]
3418b0aa:	e025      	b.n	3418b0f8 <_dtoa_r+0x588>
3418b0ac:	ee27 7b03 	vmul.f64	d7, d7, d3
3418b0b0:	e7d4      	b.n	3418b05c <_dtoa_r+0x4ec>
3418b0b2:	eeb2 5b04 	vmov.f64	d5, #36	@ 0x41200000  10.0
3418b0b6:	463d      	mov	r5, r7
3418b0b8:	ee88 6b07 	vdiv.f64	d6, d8, d7
3418b0bc:	eebd 6bc6 	vcvt.s32.f64	s12, d6
3418b0c0:	ee16 3a10 	vmov	r3, s12
3418b0c4:	eeb8 4bc6 	vcvt.f64.s32	d4, s12
3418b0c8:	3330      	adds	r3, #48	@ 0x30
3418b0ca:	eea4 8b47 	vfms.f64	d8, d4, d7
3418b0ce:	f805 3b01 	strb.w	r3, [r5], #1
3418b0d2:	1beb      	subs	r3, r5, r7
3418b0d4:	459a      	cmp	sl, r3
3418b0d6:	d130      	bne.n	3418b13a <_dtoa_r+0x5ca>
3418b0d8:	ee38 8b08 	vadd.f64	d8, d8, d8
3418b0dc:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418b0e0:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b0e4:	dc18      	bgt.n	3418b118 <_dtoa_r+0x5a8>
3418b0e6:	eeb4 8b47 	vcmp.f64	d8, d7
3418b0ea:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b0ee:	d103      	bne.n	3418b0f8 <_dtoa_r+0x588>
3418b0f0:	ee16 3a10 	vmov	r3, s12
3418b0f4:	07db      	lsls	r3, r3, #31
3418b0f6:	d40f      	bmi.n	3418b118 <_dtoa_r+0x5a8>
3418b0f8:	9901      	ldr	r1, [sp, #4]
3418b0fa:	4648      	mov	r0, r9
3418b0fc:	f000 fbc0 	bl	3418b880 <_Bfree>
3418b100:	2300      	movs	r3, #0
3418b102:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418b104:	702b      	strb	r3, [r5, #0]
3418b106:	f108 0301 	add.w	r3, r8, #1
3418b10a:	6013      	str	r3, [r2, #0]
3418b10c:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418b10e:	2b00      	cmp	r3, #0
3418b110:	f000 824e 	beq.w	3418b5b0 <_dtoa_r+0xa40>
3418b114:	601d      	str	r5, [r3, #0]
3418b116:	e24b      	b.n	3418b5b0 <_dtoa_r+0xa40>
3418b118:	f8cd 800c 	str.w	r8, [sp, #12]
3418b11c:	462b      	mov	r3, r5
3418b11e:	461d      	mov	r5, r3
3418b120:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418b124:	2a39      	cmp	r2, #57	@ 0x39
3418b126:	d105      	bne.n	3418b134 <_dtoa_r+0x5c4>
3418b128:	429f      	cmp	r7, r3
3418b12a:	d1f8      	bne.n	3418b11e <_dtoa_r+0x5ae>
3418b12c:	9a03      	ldr	r2, [sp, #12]
3418b12e:	3201      	adds	r2, #1
3418b130:	9203      	str	r2, [sp, #12]
3418b132:	2230      	movs	r2, #48	@ 0x30
3418b134:	3201      	adds	r2, #1
3418b136:	701a      	strb	r2, [r3, #0]
3418b138:	e7b5      	b.n	3418b0a6 <_dtoa_r+0x536>
3418b13a:	ee28 8b05 	vmul.f64	d8, d8, d5
3418b13e:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418b142:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b146:	d1b7      	bne.n	3418b0b8 <_dtoa_r+0x548>
3418b148:	e7d6      	b.n	3418b0f8 <_dtoa_r+0x588>
3418b14a:	bf00      	nop
3418b14c:	3418f128 	.word	0x3418f128
3418b150:	3418f100 	.word	0x3418f100
3418b154:	9906      	ldr	r1, [sp, #24]
3418b156:	2900      	cmp	r1, #0
3418b158:	f000 80ea 	beq.w	3418b330 <_dtoa_r+0x7c0>
3418b15c:	9905      	ldr	r1, [sp, #20]
3418b15e:	2901      	cmp	r1, #1
3418b160:	f300 80cc 	bgt.w	3418b2fc <_dtoa_r+0x78c>
3418b164:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418b166:	2900      	cmp	r1, #0
3418b168:	f000 80c4 	beq.w	3418b2f4 <_dtoa_r+0x784>
3418b16c:	f202 4233 	addw	r2, r2, #1075	@ 0x433
3418b170:	461e      	mov	r6, r3
3418b172:	9d02      	ldr	r5, [sp, #8]
3418b174:	9303      	str	r3, [sp, #12]
3418b176:	2101      	movs	r1, #1
3418b178:	9b02      	ldr	r3, [sp, #8]
3418b17a:	4648      	mov	r0, r9
3418b17c:	4413      	add	r3, r2
3418b17e:	9302      	str	r3, [sp, #8]
3418b180:	9b04      	ldr	r3, [sp, #16]
3418b182:	4413      	add	r3, r2
3418b184:	9304      	str	r3, [sp, #16]
3418b186:	f000 fc31 	bl	3418b9ec <__i2b>
3418b18a:	9b03      	ldr	r3, [sp, #12]
3418b18c:	4604      	mov	r4, r0
3418b18e:	b165      	cbz	r5, 3418b1aa <_dtoa_r+0x63a>
3418b190:	9a04      	ldr	r2, [sp, #16]
3418b192:	2a00      	cmp	r2, #0
3418b194:	dd09      	ble.n	3418b1aa <_dtoa_r+0x63a>
3418b196:	42aa      	cmp	r2, r5
3418b198:	9902      	ldr	r1, [sp, #8]
3418b19a:	bfa8      	it	ge
3418b19c:	462a      	movge	r2, r5
3418b19e:	1a89      	subs	r1, r1, r2
3418b1a0:	1aad      	subs	r5, r5, r2
3418b1a2:	9102      	str	r1, [sp, #8]
3418b1a4:	9904      	ldr	r1, [sp, #16]
3418b1a6:	1a8a      	subs	r2, r1, r2
3418b1a8:	9204      	str	r2, [sp, #16]
3418b1aa:	b30b      	cbz	r3, 3418b1f0 <_dtoa_r+0x680>
3418b1ac:	9a06      	ldr	r2, [sp, #24]
3418b1ae:	2a00      	cmp	r2, #0
3418b1b0:	f000 80c5 	beq.w	3418b33e <_dtoa_r+0x7ce>
3418b1b4:	2e00      	cmp	r6, #0
3418b1b6:	f000 80bf 	beq.w	3418b338 <_dtoa_r+0x7c8>
3418b1ba:	4621      	mov	r1, r4
3418b1bc:	4632      	mov	r2, r6
3418b1be:	4648      	mov	r0, r9
3418b1c0:	930b      	str	r3, [sp, #44]	@ 0x2c
3418b1c2:	f000 fcd3 	bl	3418bb6c <__pow5mult>
3418b1c6:	9a01      	ldr	r2, [sp, #4]
3418b1c8:	4601      	mov	r1, r0
3418b1ca:	4604      	mov	r4, r0
3418b1cc:	4648      	mov	r0, r9
3418b1ce:	f000 fc23 	bl	3418ba18 <__multiply>
3418b1d2:	9901      	ldr	r1, [sp, #4]
3418b1d4:	9003      	str	r0, [sp, #12]
3418b1d6:	4648      	mov	r0, r9
3418b1d8:	f000 fb52 	bl	3418b880 <_Bfree>
3418b1dc:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418b1de:	1b9b      	subs	r3, r3, r6
3418b1e0:	f000 80b0 	beq.w	3418b344 <_dtoa_r+0x7d4>
3418b1e4:	461a      	mov	r2, r3
3418b1e6:	9903      	ldr	r1, [sp, #12]
3418b1e8:	4648      	mov	r0, r9
3418b1ea:	f000 fcbf 	bl	3418bb6c <__pow5mult>
3418b1ee:	9001      	str	r0, [sp, #4]
3418b1f0:	2101      	movs	r1, #1
3418b1f2:	4648      	mov	r0, r9
3418b1f4:	f000 fbfa 	bl	3418b9ec <__i2b>
3418b1f8:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418b1fa:	4606      	mov	r6, r0
3418b1fc:	2b00      	cmp	r3, #0
3418b1fe:	f000 81dd 	beq.w	3418b5bc <_dtoa_r+0xa4c>
3418b202:	461a      	mov	r2, r3
3418b204:	4601      	mov	r1, r0
3418b206:	4648      	mov	r0, r9
3418b208:	f000 fcb0 	bl	3418bb6c <__pow5mult>
3418b20c:	9b05      	ldr	r3, [sp, #20]
3418b20e:	4606      	mov	r6, r0
3418b210:	2b01      	cmp	r3, #1
3418b212:	f300 80a0 	bgt.w	3418b356 <_dtoa_r+0x7e6>
3418b216:	9b08      	ldr	r3, [sp, #32]
3418b218:	2b00      	cmp	r3, #0
3418b21a:	f040 8096 	bne.w	3418b34a <_dtoa_r+0x7da>
3418b21e:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418b220:	f3c3 0213 	ubfx	r2, r3, #0, #20
3418b224:	2a00      	cmp	r2, #0
3418b226:	f040 8092 	bne.w	3418b34e <_dtoa_r+0x7de>
3418b22a:	f023 4200 	bic.w	r2, r3, #2147483648	@ 0x80000000
3418b22e:	0d12      	lsrs	r2, r2, #20
3418b230:	0512      	lsls	r2, r2, #20
3418b232:	2a00      	cmp	r2, #0
3418b234:	f000 808d 	beq.w	3418b352 <_dtoa_r+0x7e2>
3418b238:	9b02      	ldr	r3, [sp, #8]
3418b23a:	3301      	adds	r3, #1
3418b23c:	9302      	str	r3, [sp, #8]
3418b23e:	9b04      	ldr	r3, [sp, #16]
3418b240:	3301      	adds	r3, #1
3418b242:	9304      	str	r3, [sp, #16]
3418b244:	2301      	movs	r3, #1
3418b246:	930b      	str	r3, [sp, #44]	@ 0x2c
3418b248:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418b24a:	2b00      	cmp	r3, #0
3418b24c:	f000 81bc 	beq.w	3418b5c8 <_dtoa_r+0xa58>
3418b250:	6932      	ldr	r2, [r6, #16]
3418b252:	eb06 0282 	add.w	r2, r6, r2, lsl #2
3418b256:	6910      	ldr	r0, [r2, #16]
3418b258:	f000 fb7c 	bl	3418b954 <__hi0bits>
3418b25c:	f1c0 0020 	rsb	r0, r0, #32
3418b260:	9b04      	ldr	r3, [sp, #16]
3418b262:	4418      	add	r0, r3
3418b264:	f010 001f 	ands.w	r0, r0, #31
3418b268:	f000 8081 	beq.w	3418b36e <_dtoa_r+0x7fe>
3418b26c:	f1c0 0220 	rsb	r2, r0, #32
3418b270:	2a04      	cmp	r2, #4
3418b272:	dd73      	ble.n	3418b35c <_dtoa_r+0x7ec>
3418b274:	f1c0 001c 	rsb	r0, r0, #28
3418b278:	9b02      	ldr	r3, [sp, #8]
3418b27a:	4403      	add	r3, r0
3418b27c:	4405      	add	r5, r0
3418b27e:	9302      	str	r3, [sp, #8]
3418b280:	9b04      	ldr	r3, [sp, #16]
3418b282:	4403      	add	r3, r0
3418b284:	9304      	str	r3, [sp, #16]
3418b286:	9b02      	ldr	r3, [sp, #8]
3418b288:	2b00      	cmp	r3, #0
3418b28a:	dd05      	ble.n	3418b298 <_dtoa_r+0x728>
3418b28c:	461a      	mov	r2, r3
3418b28e:	9901      	ldr	r1, [sp, #4]
3418b290:	4648      	mov	r0, r9
3418b292:	f000 fcc7 	bl	3418bc24 <__lshift>
3418b296:	9001      	str	r0, [sp, #4]
3418b298:	9b04      	ldr	r3, [sp, #16]
3418b29a:	2b00      	cmp	r3, #0
3418b29c:	dd05      	ble.n	3418b2aa <_dtoa_r+0x73a>
3418b29e:	4631      	mov	r1, r6
3418b2a0:	461a      	mov	r2, r3
3418b2a2:	4648      	mov	r0, r9
3418b2a4:	f000 fcbe 	bl	3418bc24 <__lshift>
3418b2a8:	4606      	mov	r6, r0
3418b2aa:	9b0c      	ldr	r3, [sp, #48]	@ 0x30
3418b2ac:	2b00      	cmp	r3, #0
3418b2ae:	d060      	beq.n	3418b372 <_dtoa_r+0x802>
3418b2b0:	4631      	mov	r1, r6
3418b2b2:	9801      	ldr	r0, [sp, #4]
3418b2b4:	f000 fd22 	bl	3418bcfc <__mcmp>
3418b2b8:	2800      	cmp	r0, #0
3418b2ba:	da5a      	bge.n	3418b372 <_dtoa_r+0x802>
3418b2bc:	f108 33ff 	add.w	r3, r8, #4294967295	@ 0xffffffff
3418b2c0:	220a      	movs	r2, #10
3418b2c2:	9901      	ldr	r1, [sp, #4]
3418b2c4:	4648      	mov	r0, r9
3418b2c6:	9303      	str	r3, [sp, #12]
3418b2c8:	2300      	movs	r3, #0
3418b2ca:	f000 fafb 	bl	3418b8c4 <__multadd>
3418b2ce:	9b06      	ldr	r3, [sp, #24]
3418b2d0:	9001      	str	r0, [sp, #4]
3418b2d2:	2b00      	cmp	r3, #0
3418b2d4:	f000 817a 	beq.w	3418b5cc <_dtoa_r+0xa5c>
3418b2d8:	4621      	mov	r1, r4
3418b2da:	2300      	movs	r3, #0
3418b2dc:	220a      	movs	r2, #10
3418b2de:	4648      	mov	r0, r9
3418b2e0:	f000 faf0 	bl	3418b8c4 <__multadd>
3418b2e4:	f1bb 0f00 	cmp.w	fp, #0
3418b2e8:	4604      	mov	r4, r0
3418b2ea:	dc6e      	bgt.n	3418b3ca <_dtoa_r+0x85a>
3418b2ec:	9b05      	ldr	r3, [sp, #20]
3418b2ee:	2b02      	cmp	r3, #2
3418b2f0:	dc48      	bgt.n	3418b384 <_dtoa_r+0x814>
3418b2f2:	e06a      	b.n	3418b3ca <_dtoa_r+0x85a>
3418b2f4:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418b2f6:	f1c2 0236 	rsb	r2, r2, #54	@ 0x36
3418b2fa:	e739      	b.n	3418b170 <_dtoa_r+0x600>
3418b2fc:	f10a 36ff 	add.w	r6, sl, #4294967295	@ 0xffffffff
3418b300:	42b3      	cmp	r3, r6
3418b302:	db07      	blt.n	3418b314 <_dtoa_r+0x7a4>
3418b304:	f1ba 0f00 	cmp.w	sl, #0
3418b308:	eba3 0606 	sub.w	r6, r3, r6
3418b30c:	db0b      	blt.n	3418b326 <_dtoa_r+0x7b6>
3418b30e:	9d02      	ldr	r5, [sp, #8]
3418b310:	4652      	mov	r2, sl
3418b312:	e72f      	b.n	3418b174 <_dtoa_r+0x604>
3418b314:	1af2      	subs	r2, r6, r3
3418b316:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418b318:	9d02      	ldr	r5, [sp, #8]
3418b31a:	4413      	add	r3, r2
3418b31c:	4652      	mov	r2, sl
3418b31e:	930a      	str	r3, [sp, #40]	@ 0x28
3418b320:	4633      	mov	r3, r6
3418b322:	2600      	movs	r6, #0
3418b324:	e726      	b.n	3418b174 <_dtoa_r+0x604>
3418b326:	9a02      	ldr	r2, [sp, #8]
3418b328:	eba2 050a 	sub.w	r5, r2, sl
3418b32c:	2200      	movs	r2, #0
3418b32e:	e721      	b.n	3418b174 <_dtoa_r+0x604>
3418b330:	461e      	mov	r6, r3
3418b332:	9d02      	ldr	r5, [sp, #8]
3418b334:	9c06      	ldr	r4, [sp, #24]
3418b336:	e72a      	b.n	3418b18e <_dtoa_r+0x61e>
3418b338:	9a01      	ldr	r2, [sp, #4]
3418b33a:	9203      	str	r2, [sp, #12]
3418b33c:	e752      	b.n	3418b1e4 <_dtoa_r+0x674>
3418b33e:	461a      	mov	r2, r3
3418b340:	9901      	ldr	r1, [sp, #4]
3418b342:	e751      	b.n	3418b1e8 <_dtoa_r+0x678>
3418b344:	9b03      	ldr	r3, [sp, #12]
3418b346:	9301      	str	r3, [sp, #4]
3418b348:	e752      	b.n	3418b1f0 <_dtoa_r+0x680>
3418b34a:	2300      	movs	r3, #0
3418b34c:	e77b      	b.n	3418b246 <_dtoa_r+0x6d6>
3418b34e:	9b08      	ldr	r3, [sp, #32]
3418b350:	e779      	b.n	3418b246 <_dtoa_r+0x6d6>
3418b352:	920b      	str	r2, [sp, #44]	@ 0x2c
3418b354:	e778      	b.n	3418b248 <_dtoa_r+0x6d8>
3418b356:	2300      	movs	r3, #0
3418b358:	930b      	str	r3, [sp, #44]	@ 0x2c
3418b35a:	e779      	b.n	3418b250 <_dtoa_r+0x6e0>
3418b35c:	d093      	beq.n	3418b286 <_dtoa_r+0x716>
3418b35e:	321c      	adds	r2, #28
3418b360:	9b02      	ldr	r3, [sp, #8]
3418b362:	4413      	add	r3, r2
3418b364:	4415      	add	r5, r2
3418b366:	9302      	str	r3, [sp, #8]
3418b368:	9b04      	ldr	r3, [sp, #16]
3418b36a:	4413      	add	r3, r2
3418b36c:	e78a      	b.n	3418b284 <_dtoa_r+0x714>
3418b36e:	4602      	mov	r2, r0
3418b370:	e7f5      	b.n	3418b35e <_dtoa_r+0x7ee>
3418b372:	f1ba 0f00 	cmp.w	sl, #0
3418b376:	46d3      	mov	fp, sl
3418b378:	f8cd 800c 	str.w	r8, [sp, #12]
3418b37c:	dc21      	bgt.n	3418b3c2 <_dtoa_r+0x852>
3418b37e:	9b05      	ldr	r3, [sp, #20]
3418b380:	2b02      	cmp	r3, #2
3418b382:	dd1e      	ble.n	3418b3c2 <_dtoa_r+0x852>
3418b384:	f1bb 0f00 	cmp.w	fp, #0
3418b388:	f47f addf 	bne.w	3418af4a <_dtoa_r+0x3da>
3418b38c:	4631      	mov	r1, r6
3418b38e:	465b      	mov	r3, fp
3418b390:	2205      	movs	r2, #5
3418b392:	4648      	mov	r0, r9
3418b394:	f000 fa96 	bl	3418b8c4 <__multadd>
3418b398:	4601      	mov	r1, r0
3418b39a:	4606      	mov	r6, r0
3418b39c:	9801      	ldr	r0, [sp, #4]
3418b39e:	f000 fcad 	bl	3418bcfc <__mcmp>
3418b3a2:	2800      	cmp	r0, #0
3418b3a4:	f77f add1 	ble.w	3418af4a <_dtoa_r+0x3da>
3418b3a8:	2331      	movs	r3, #49	@ 0x31
3418b3aa:	463d      	mov	r5, r7
3418b3ac:	f805 3b01 	strb.w	r3, [r5], #1
3418b3b0:	9b03      	ldr	r3, [sp, #12]
3418b3b2:	3301      	adds	r3, #1
3418b3b4:	9303      	str	r3, [sp, #12]
3418b3b6:	e5cc      	b.n	3418af52 <_dtoa_r+0x3e2>
3418b3b8:	4656      	mov	r6, sl
3418b3ba:	f8cd 800c 	str.w	r8, [sp, #12]
3418b3be:	4634      	mov	r4, r6
3418b3c0:	e7f2      	b.n	3418b3a8 <_dtoa_r+0x838>
3418b3c2:	9b06      	ldr	r3, [sp, #24]
3418b3c4:	2b00      	cmp	r3, #0
3418b3c6:	f000 8105 	beq.w	3418b5d4 <_dtoa_r+0xa64>
3418b3ca:	2d00      	cmp	r5, #0
3418b3cc:	dd05      	ble.n	3418b3da <_dtoa_r+0x86a>
3418b3ce:	4621      	mov	r1, r4
3418b3d0:	462a      	mov	r2, r5
3418b3d2:	4648      	mov	r0, r9
3418b3d4:	f000 fc26 	bl	3418bc24 <__lshift>
3418b3d8:	4604      	mov	r4, r0
3418b3da:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418b3dc:	2b00      	cmp	r3, #0
3418b3de:	d057      	beq.n	3418b490 <_dtoa_r+0x920>
3418b3e0:	6861      	ldr	r1, [r4, #4]
3418b3e2:	4648      	mov	r0, r9
3418b3e4:	f000 fa0e 	bl	3418b804 <_Balloc>
3418b3e8:	4605      	mov	r5, r0
3418b3ea:	b928      	cbnz	r0, 3418b3f8 <_dtoa_r+0x888>
3418b3ec:	4b83      	ldr	r3, [pc, #524]	@ (3418b5fc <_dtoa_r+0xa8c>)
3418b3ee:	4602      	mov	r2, r0
3418b3f0:	f240 21ef 	movw	r1, #751	@ 0x2ef
3418b3f4:	f7ff bbd5 	b.w	3418aba2 <_dtoa_r+0x32>
3418b3f8:	6922      	ldr	r2, [r4, #16]
3418b3fa:	f104 010c 	add.w	r1, r4, #12
3418b3fe:	300c      	adds	r0, #12
3418b400:	3202      	adds	r2, #2
3418b402:	0092      	lsls	r2, r2, #2
3418b404:	f7ff fb19 	bl	3418aa3a <memcpy>
3418b408:	2201      	movs	r2, #1
3418b40a:	4629      	mov	r1, r5
3418b40c:	4648      	mov	r0, r9
3418b40e:	f000 fc09 	bl	3418bc24 <__lshift>
3418b412:	4680      	mov	r8, r0
3418b414:	1c7b      	adds	r3, r7, #1
3418b416:	9302      	str	r3, [sp, #8]
3418b418:	eb07 030b 	add.w	r3, r7, fp
3418b41c:	930a      	str	r3, [sp, #40]	@ 0x28
3418b41e:	9b08      	ldr	r3, [sp, #32]
3418b420:	f003 0301 	and.w	r3, r3, #1
3418b424:	9307      	str	r3, [sp, #28]
3418b426:	9b02      	ldr	r3, [sp, #8]
3418b428:	4631      	mov	r1, r6
3418b42a:	9801      	ldr	r0, [sp, #4]
3418b42c:	f103 3bff 	add.w	fp, r3, #4294967295	@ 0xffffffff
3418b430:	f7ff fb10 	bl	3418aa54 <quorem>
3418b434:	4621      	mov	r1, r4
3418b436:	9004      	str	r0, [sp, #16]
3418b438:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418b43c:	9801      	ldr	r0, [sp, #4]
3418b43e:	f000 fc5d 	bl	3418bcfc <__mcmp>
3418b442:	4642      	mov	r2, r8
3418b444:	9006      	str	r0, [sp, #24]
3418b446:	4631      	mov	r1, r6
3418b448:	4648      	mov	r0, r9
3418b44a:	f000 fc73 	bl	3418bd34 <__mdiff>
3418b44e:	68c2      	ldr	r2, [r0, #12]
3418b450:	4605      	mov	r5, r0
3418b452:	b9fa      	cbnz	r2, 3418b494 <_dtoa_r+0x924>
3418b454:	4601      	mov	r1, r0
3418b456:	9801      	ldr	r0, [sp, #4]
3418b458:	f000 fc50 	bl	3418bcfc <__mcmp>
3418b45c:	4602      	mov	r2, r0
3418b45e:	4629      	mov	r1, r5
3418b460:	4648      	mov	r0, r9
3418b462:	9208      	str	r2, [sp, #32]
3418b464:	f000 fa0c 	bl	3418b880 <_Bfree>
3418b468:	9b05      	ldr	r3, [sp, #20]
3418b46a:	9a08      	ldr	r2, [sp, #32]
3418b46c:	9d02      	ldr	r5, [sp, #8]
3418b46e:	ea42 0103 	orr.w	r1, r2, r3
3418b472:	9b07      	ldr	r3, [sp, #28]
3418b474:	4319      	orrs	r1, r3
3418b476:	d10f      	bne.n	3418b498 <_dtoa_r+0x928>
3418b478:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418b47c:	d028      	beq.n	3418b4d0 <_dtoa_r+0x960>
3418b47e:	9b06      	ldr	r3, [sp, #24]
3418b480:	2b00      	cmp	r3, #0
3418b482:	dd02      	ble.n	3418b48a <_dtoa_r+0x91a>
3418b484:	9b04      	ldr	r3, [sp, #16]
3418b486:	f103 0a31 	add.w	sl, r3, #49	@ 0x31
3418b48a:	f88b a000 	strb.w	sl, [fp]
3418b48e:	e562      	b.n	3418af56 <_dtoa_r+0x3e6>
3418b490:	46a0      	mov	r8, r4
3418b492:	e7bf      	b.n	3418b414 <_dtoa_r+0x8a4>
3418b494:	2201      	movs	r2, #1
3418b496:	e7e2      	b.n	3418b45e <_dtoa_r+0x8ee>
3418b498:	9b06      	ldr	r3, [sp, #24]
3418b49a:	2b00      	cmp	r3, #0
3418b49c:	db04      	blt.n	3418b4a8 <_dtoa_r+0x938>
3418b49e:	9905      	ldr	r1, [sp, #20]
3418b4a0:	430b      	orrs	r3, r1
3418b4a2:	9907      	ldr	r1, [sp, #28]
3418b4a4:	430b      	orrs	r3, r1
3418b4a6:	d120      	bne.n	3418b4ea <_dtoa_r+0x97a>
3418b4a8:	2a00      	cmp	r2, #0
3418b4aa:	ddee      	ble.n	3418b48a <_dtoa_r+0x91a>
3418b4ac:	2201      	movs	r2, #1
3418b4ae:	9901      	ldr	r1, [sp, #4]
3418b4b0:	4648      	mov	r0, r9
3418b4b2:	f000 fbb7 	bl	3418bc24 <__lshift>
3418b4b6:	4631      	mov	r1, r6
3418b4b8:	9001      	str	r0, [sp, #4]
3418b4ba:	f000 fc1f 	bl	3418bcfc <__mcmp>
3418b4be:	2800      	cmp	r0, #0
3418b4c0:	dc03      	bgt.n	3418b4ca <_dtoa_r+0x95a>
3418b4c2:	d1e2      	bne.n	3418b48a <_dtoa_r+0x91a>
3418b4c4:	f01a 0f01 	tst.w	sl, #1
3418b4c8:	d0df      	beq.n	3418b48a <_dtoa_r+0x91a>
3418b4ca:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418b4ce:	d1d9      	bne.n	3418b484 <_dtoa_r+0x914>
3418b4d0:	2339      	movs	r3, #57	@ 0x39
3418b4d2:	f88b 3000 	strb.w	r3, [fp]
3418b4d6:	462b      	mov	r3, r5
3418b4d8:	461d      	mov	r5, r3
3418b4da:	3b01      	subs	r3, #1
3418b4dc:	f815 2c01 	ldrb.w	r2, [r5, #-1]
3418b4e0:	2a39      	cmp	r2, #57	@ 0x39
3418b4e2:	d056      	beq.n	3418b592 <_dtoa_r+0xa22>
3418b4e4:	3201      	adds	r2, #1
3418b4e6:	701a      	strb	r2, [r3, #0]
3418b4e8:	e535      	b.n	3418af56 <_dtoa_r+0x3e6>
3418b4ea:	2a00      	cmp	r2, #0
3418b4ec:	dd07      	ble.n	3418b4fe <_dtoa_r+0x98e>
3418b4ee:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418b4f2:	d0ed      	beq.n	3418b4d0 <_dtoa_r+0x960>
3418b4f4:	f10a 0301 	add.w	r3, sl, #1
3418b4f8:	f88b 3000 	strb.w	r3, [fp]
3418b4fc:	e52b      	b.n	3418af56 <_dtoa_r+0x3e6>
3418b4fe:	9b02      	ldr	r3, [sp, #8]
3418b500:	9a02      	ldr	r2, [sp, #8]
3418b502:	f803 ac01 	strb.w	sl, [r3, #-1]
3418b506:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418b508:	4293      	cmp	r3, r2
3418b50a:	d02c      	beq.n	3418b566 <_dtoa_r+0x9f6>
3418b50c:	2300      	movs	r3, #0
3418b50e:	220a      	movs	r2, #10
3418b510:	9901      	ldr	r1, [sp, #4]
3418b512:	4648      	mov	r0, r9
3418b514:	f000 f9d6 	bl	3418b8c4 <__multadd>
3418b518:	4544      	cmp	r4, r8
3418b51a:	9001      	str	r0, [sp, #4]
3418b51c:	f04f 0300 	mov.w	r3, #0
3418b520:	f04f 020a 	mov.w	r2, #10
3418b524:	4621      	mov	r1, r4
3418b526:	4648      	mov	r0, r9
3418b528:	d107      	bne.n	3418b53a <_dtoa_r+0x9ca>
3418b52a:	f000 f9cb 	bl	3418b8c4 <__multadd>
3418b52e:	4604      	mov	r4, r0
3418b530:	4680      	mov	r8, r0
3418b532:	9b02      	ldr	r3, [sp, #8]
3418b534:	3301      	adds	r3, #1
3418b536:	9302      	str	r3, [sp, #8]
3418b538:	e775      	b.n	3418b426 <_dtoa_r+0x8b6>
3418b53a:	f000 f9c3 	bl	3418b8c4 <__multadd>
3418b53e:	4641      	mov	r1, r8
3418b540:	4604      	mov	r4, r0
3418b542:	2300      	movs	r3, #0
3418b544:	220a      	movs	r2, #10
3418b546:	4648      	mov	r0, r9
3418b548:	f000 f9bc 	bl	3418b8c4 <__multadd>
3418b54c:	4680      	mov	r8, r0
3418b54e:	e7f0      	b.n	3418b532 <_dtoa_r+0x9c2>
3418b550:	f1bb 0f00 	cmp.w	fp, #0
3418b554:	f10b 35ff 	add.w	r5, fp, #4294967295	@ 0xffffffff
3418b558:	f107 0201 	add.w	r2, r7, #1
3418b55c:	46a0      	mov	r8, r4
3418b55e:	bfd8      	it	le
3418b560:	2500      	movle	r5, #0
3418b562:	2400      	movs	r4, #0
3418b564:	4415      	add	r5, r2
3418b566:	2201      	movs	r2, #1
3418b568:	9901      	ldr	r1, [sp, #4]
3418b56a:	4648      	mov	r0, r9
3418b56c:	f000 fb5a 	bl	3418bc24 <__lshift>
3418b570:	4631      	mov	r1, r6
3418b572:	9001      	str	r0, [sp, #4]
3418b574:	f000 fbc2 	bl	3418bcfc <__mcmp>
3418b578:	2800      	cmp	r0, #0
3418b57a:	dcac      	bgt.n	3418b4d6 <_dtoa_r+0x966>
3418b57c:	d102      	bne.n	3418b584 <_dtoa_r+0xa14>
3418b57e:	f01a 0f01 	tst.w	sl, #1
3418b582:	d1a8      	bne.n	3418b4d6 <_dtoa_r+0x966>
3418b584:	462b      	mov	r3, r5
3418b586:	461d      	mov	r5, r3
3418b588:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418b58c:	2a30      	cmp	r2, #48	@ 0x30
3418b58e:	d0fa      	beq.n	3418b586 <_dtoa_r+0xa16>
3418b590:	e4e1      	b.n	3418af56 <_dtoa_r+0x3e6>
3418b592:	429f      	cmp	r7, r3
3418b594:	d1a0      	bne.n	3418b4d8 <_dtoa_r+0x968>
3418b596:	9b03      	ldr	r3, [sp, #12]
3418b598:	3301      	adds	r3, #1
3418b59a:	9303      	str	r3, [sp, #12]
3418b59c:	2331      	movs	r3, #49	@ 0x31
3418b59e:	703b      	strb	r3, [r7, #0]
3418b5a0:	e4d9      	b.n	3418af56 <_dtoa_r+0x3e6>
3418b5a2:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418b5a4:	4f16      	ldr	r7, [pc, #88]	@ (3418b600 <_dtoa_r+0xa90>)
3418b5a6:	b11b      	cbz	r3, 3418b5b0 <_dtoa_r+0xa40>
3418b5a8:	f107 0308 	add.w	r3, r7, #8
3418b5ac:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418b5ae:	6013      	str	r3, [r2, #0]
3418b5b0:	4638      	mov	r0, r7
3418b5b2:	b011      	add	sp, #68	@ 0x44
3418b5b4:	ecbd 8b02 	vpop	{d8}
3418b5b8:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b5bc:	9b05      	ldr	r3, [sp, #20]
3418b5be:	2b01      	cmp	r3, #1
3418b5c0:	f77f ae29 	ble.w	3418b216 <_dtoa_r+0x6a6>
3418b5c4:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418b5c6:	930b      	str	r3, [sp, #44]	@ 0x2c
3418b5c8:	2001      	movs	r0, #1
3418b5ca:	e649      	b.n	3418b260 <_dtoa_r+0x6f0>
3418b5cc:	f1bb 0f00 	cmp.w	fp, #0
3418b5d0:	f77f aed5 	ble.w	3418b37e <_dtoa_r+0x80e>
3418b5d4:	463d      	mov	r5, r7
3418b5d6:	4631      	mov	r1, r6
3418b5d8:	9801      	ldr	r0, [sp, #4]
3418b5da:	f7ff fa3b 	bl	3418aa54 <quorem>
3418b5de:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418b5e2:	f805 ab01 	strb.w	sl, [r5], #1
3418b5e6:	1bea      	subs	r2, r5, r7
3418b5e8:	4593      	cmp	fp, r2
3418b5ea:	ddb1      	ble.n	3418b550 <_dtoa_r+0x9e0>
3418b5ec:	2300      	movs	r3, #0
3418b5ee:	220a      	movs	r2, #10
3418b5f0:	9901      	ldr	r1, [sp, #4]
3418b5f2:	4648      	mov	r0, r9
3418b5f4:	f000 f966 	bl	3418b8c4 <__multadd>
3418b5f8:	9001      	str	r0, [sp, #4]
3418b5fa:	e7ec      	b.n	3418b5d6 <_dtoa_r+0xa66>
3418b5fc:	3418f030 	.word	0x3418f030
3418b600:	3418efb4 	.word	0x3418efb4

3418b604 <_free_r>:
3418b604:	b538      	push	{r3, r4, r5, lr}
3418b606:	4605      	mov	r5, r0
3418b608:	2900      	cmp	r1, #0
3418b60a:	d041      	beq.n	3418b690 <_free_r+0x8c>
3418b60c:	f851 3c04 	ldr.w	r3, [r1, #-4]
3418b610:	1f0c      	subs	r4, r1, #4
3418b612:	2b00      	cmp	r3, #0
3418b614:	bfb8      	it	lt
3418b616:	18e4      	addlt	r4, r4, r3
3418b618:	f000 f8e8 	bl	3418b7ec <__malloc_lock>
3418b61c:	4a1d      	ldr	r2, [pc, #116]	@ (3418b694 <_free_r+0x90>)
3418b61e:	6813      	ldr	r3, [r2, #0]
3418b620:	b933      	cbnz	r3, 3418b630 <_free_r+0x2c>
3418b622:	6063      	str	r3, [r4, #4]
3418b624:	6014      	str	r4, [r2, #0]
3418b626:	4628      	mov	r0, r5
3418b628:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418b62c:	f000 b8e4 	b.w	3418b7f8 <__malloc_unlock>
3418b630:	42a3      	cmp	r3, r4
3418b632:	d908      	bls.n	3418b646 <_free_r+0x42>
3418b634:	6820      	ldr	r0, [r4, #0]
3418b636:	1821      	adds	r1, r4, r0
3418b638:	428b      	cmp	r3, r1
3418b63a:	bf01      	itttt	eq
3418b63c:	6819      	ldreq	r1, [r3, #0]
3418b63e:	685b      	ldreq	r3, [r3, #4]
3418b640:	1809      	addeq	r1, r1, r0
3418b642:	6021      	streq	r1, [r4, #0]
3418b644:	e7ed      	b.n	3418b622 <_free_r+0x1e>
3418b646:	461a      	mov	r2, r3
3418b648:	685b      	ldr	r3, [r3, #4]
3418b64a:	b10b      	cbz	r3, 3418b650 <_free_r+0x4c>
3418b64c:	42a3      	cmp	r3, r4
3418b64e:	d9fa      	bls.n	3418b646 <_free_r+0x42>
3418b650:	6811      	ldr	r1, [r2, #0]
3418b652:	1850      	adds	r0, r2, r1
3418b654:	42a0      	cmp	r0, r4
3418b656:	d10b      	bne.n	3418b670 <_free_r+0x6c>
3418b658:	6820      	ldr	r0, [r4, #0]
3418b65a:	4401      	add	r1, r0
3418b65c:	1850      	adds	r0, r2, r1
3418b65e:	6011      	str	r1, [r2, #0]
3418b660:	4283      	cmp	r3, r0
3418b662:	d1e0      	bne.n	3418b626 <_free_r+0x22>
3418b664:	6818      	ldr	r0, [r3, #0]
3418b666:	685b      	ldr	r3, [r3, #4]
3418b668:	4408      	add	r0, r1
3418b66a:	6053      	str	r3, [r2, #4]
3418b66c:	6010      	str	r0, [r2, #0]
3418b66e:	e7da      	b.n	3418b626 <_free_r+0x22>
3418b670:	d902      	bls.n	3418b678 <_free_r+0x74>
3418b672:	230c      	movs	r3, #12
3418b674:	602b      	str	r3, [r5, #0]
3418b676:	e7d6      	b.n	3418b626 <_free_r+0x22>
3418b678:	6820      	ldr	r0, [r4, #0]
3418b67a:	1821      	adds	r1, r4, r0
3418b67c:	428b      	cmp	r3, r1
3418b67e:	bf02      	ittt	eq
3418b680:	6819      	ldreq	r1, [r3, #0]
3418b682:	685b      	ldreq	r3, [r3, #4]
3418b684:	1809      	addeq	r1, r1, r0
3418b686:	6063      	str	r3, [r4, #4]
3418b688:	bf08      	it	eq
3418b68a:	6021      	streq	r1, [r4, #0]
3418b68c:	6054      	str	r4, [r2, #4]
3418b68e:	e7ca      	b.n	3418b626 <_free_r+0x22>
3418b690:	bd38      	pop	{r3, r4, r5, pc}
3418b692:	bf00      	nop
3418b694:	341ca840 	.word	0x341ca840

3418b698 <malloc>:
3418b698:	4b02      	ldr	r3, [pc, #8]	@ (3418b6a4 <malloc+0xc>)
3418b69a:	4601      	mov	r1, r0
3418b69c:	6818      	ldr	r0, [r3, #0]
3418b69e:	f000 b825 	b.w	3418b6ec <_malloc_r>
3418b6a2:	bf00      	nop
3418b6a4:	341c3820 	.word	0x341c3820

3418b6a8 <sbrk_aligned>:
3418b6a8:	b570      	push	{r4, r5, r6, lr}
3418b6aa:	4e0f      	ldr	r6, [pc, #60]	@ (3418b6e8 <sbrk_aligned+0x40>)
3418b6ac:	460c      	mov	r4, r1
3418b6ae:	4605      	mov	r5, r0
3418b6b0:	6831      	ldr	r1, [r6, #0]
3418b6b2:	b911      	cbnz	r1, 3418b6ba <sbrk_aligned+0x12>
3418b6b4:	f000 fe98 	bl	3418c3e8 <_sbrk_r>
3418b6b8:	6030      	str	r0, [r6, #0]
3418b6ba:	4621      	mov	r1, r4
3418b6bc:	4628      	mov	r0, r5
3418b6be:	f000 fe93 	bl	3418c3e8 <_sbrk_r>
3418b6c2:	1c43      	adds	r3, r0, #1
3418b6c4:	d103      	bne.n	3418b6ce <sbrk_aligned+0x26>
3418b6c6:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
3418b6ca:	4620      	mov	r0, r4
3418b6cc:	bd70      	pop	{r4, r5, r6, pc}
3418b6ce:	1cc4      	adds	r4, r0, #3
3418b6d0:	f024 0403 	bic.w	r4, r4, #3
3418b6d4:	42a0      	cmp	r0, r4
3418b6d6:	d0f8      	beq.n	3418b6ca <sbrk_aligned+0x22>
3418b6d8:	1a21      	subs	r1, r4, r0
3418b6da:	4628      	mov	r0, r5
3418b6dc:	f000 fe84 	bl	3418c3e8 <_sbrk_r>
3418b6e0:	3001      	adds	r0, #1
3418b6e2:	d1f2      	bne.n	3418b6ca <sbrk_aligned+0x22>
3418b6e4:	e7ef      	b.n	3418b6c6 <sbrk_aligned+0x1e>
3418b6e6:	bf00      	nop
3418b6e8:	341ca83c 	.word	0x341ca83c

3418b6ec <_malloc_r>:
3418b6ec:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418b6f0:	1ccd      	adds	r5, r1, #3
3418b6f2:	4606      	mov	r6, r0
3418b6f4:	f025 0503 	bic.w	r5, r5, #3
3418b6f8:	3508      	adds	r5, #8
3418b6fa:	2d0c      	cmp	r5, #12
3418b6fc:	bf38      	it	cc
3418b6fe:	250c      	movcc	r5, #12
3418b700:	2d00      	cmp	r5, #0
3418b702:	db01      	blt.n	3418b708 <_malloc_r+0x1c>
3418b704:	42a9      	cmp	r1, r5
3418b706:	d904      	bls.n	3418b712 <_malloc_r+0x26>
3418b708:	230c      	movs	r3, #12
3418b70a:	6033      	str	r3, [r6, #0]
3418b70c:	2000      	movs	r0, #0
3418b70e:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418b712:	f8df 80d4 	ldr.w	r8, [pc, #212]	@ 3418b7e8 <_malloc_r+0xfc>
3418b716:	f000 f869 	bl	3418b7ec <__malloc_lock>
3418b71a:	f8d8 3000 	ldr.w	r3, [r8]
3418b71e:	461c      	mov	r4, r3
3418b720:	bb44      	cbnz	r4, 3418b774 <_malloc_r+0x88>
3418b722:	4629      	mov	r1, r5
3418b724:	4630      	mov	r0, r6
3418b726:	f7ff ffbf 	bl	3418b6a8 <sbrk_aligned>
3418b72a:	1c43      	adds	r3, r0, #1
3418b72c:	4604      	mov	r4, r0
3418b72e:	d158      	bne.n	3418b7e2 <_malloc_r+0xf6>
3418b730:	f8d8 4000 	ldr.w	r4, [r8]
3418b734:	4627      	mov	r7, r4
3418b736:	2f00      	cmp	r7, #0
3418b738:	d143      	bne.n	3418b7c2 <_malloc_r+0xd6>
3418b73a:	2c00      	cmp	r4, #0
3418b73c:	d04b      	beq.n	3418b7d6 <_malloc_r+0xea>
3418b73e:	6823      	ldr	r3, [r4, #0]
3418b740:	4639      	mov	r1, r7
3418b742:	4630      	mov	r0, r6
3418b744:	eb04 0903 	add.w	r9, r4, r3
3418b748:	f000 fe4e 	bl	3418c3e8 <_sbrk_r>
3418b74c:	4581      	cmp	r9, r0
3418b74e:	d142      	bne.n	3418b7d6 <_malloc_r+0xea>
3418b750:	6821      	ldr	r1, [r4, #0]
3418b752:	4630      	mov	r0, r6
3418b754:	1a6d      	subs	r5, r5, r1
3418b756:	4629      	mov	r1, r5
3418b758:	f7ff ffa6 	bl	3418b6a8 <sbrk_aligned>
3418b75c:	3001      	adds	r0, #1
3418b75e:	d03a      	beq.n	3418b7d6 <_malloc_r+0xea>
3418b760:	6823      	ldr	r3, [r4, #0]
3418b762:	442b      	add	r3, r5
3418b764:	6023      	str	r3, [r4, #0]
3418b766:	f8d8 3000 	ldr.w	r3, [r8]
3418b76a:	685a      	ldr	r2, [r3, #4]
3418b76c:	bb62      	cbnz	r2, 3418b7c8 <_malloc_r+0xdc>
3418b76e:	f8c8 7000 	str.w	r7, [r8]
3418b772:	e00f      	b.n	3418b794 <_malloc_r+0xa8>
3418b774:	6822      	ldr	r2, [r4, #0]
3418b776:	1b52      	subs	r2, r2, r5
3418b778:	d420      	bmi.n	3418b7bc <_malloc_r+0xd0>
3418b77a:	2a0b      	cmp	r2, #11
3418b77c:	d917      	bls.n	3418b7ae <_malloc_r+0xc2>
3418b77e:	1961      	adds	r1, r4, r5
3418b780:	42a3      	cmp	r3, r4
3418b782:	6025      	str	r5, [r4, #0]
3418b784:	bf18      	it	ne
3418b786:	6059      	strne	r1, [r3, #4]
3418b788:	6863      	ldr	r3, [r4, #4]
3418b78a:	bf08      	it	eq
3418b78c:	f8c8 1000 	streq.w	r1, [r8]
3418b790:	5162      	str	r2, [r4, r5]
3418b792:	604b      	str	r3, [r1, #4]
3418b794:	4630      	mov	r0, r6
3418b796:	f000 f82f 	bl	3418b7f8 <__malloc_unlock>
3418b79a:	f104 000b 	add.w	r0, r4, #11
3418b79e:	1d23      	adds	r3, r4, #4
3418b7a0:	f020 0007 	bic.w	r0, r0, #7
3418b7a4:	1ac2      	subs	r2, r0, r3
3418b7a6:	bf1c      	itt	ne
3418b7a8:	1a1b      	subne	r3, r3, r0
3418b7aa:	50a3      	strne	r3, [r4, r2]
3418b7ac:	e7af      	b.n	3418b70e <_malloc_r+0x22>
3418b7ae:	6862      	ldr	r2, [r4, #4]
3418b7b0:	42a3      	cmp	r3, r4
3418b7b2:	bf0c      	ite	eq
3418b7b4:	f8c8 2000 	streq.w	r2, [r8]
3418b7b8:	605a      	strne	r2, [r3, #4]
3418b7ba:	e7eb      	b.n	3418b794 <_malloc_r+0xa8>
3418b7bc:	4623      	mov	r3, r4
3418b7be:	6864      	ldr	r4, [r4, #4]
3418b7c0:	e7ae      	b.n	3418b720 <_malloc_r+0x34>
3418b7c2:	463c      	mov	r4, r7
3418b7c4:	687f      	ldr	r7, [r7, #4]
3418b7c6:	e7b6      	b.n	3418b736 <_malloc_r+0x4a>
3418b7c8:	461a      	mov	r2, r3
3418b7ca:	685b      	ldr	r3, [r3, #4]
3418b7cc:	42a3      	cmp	r3, r4
3418b7ce:	d1fb      	bne.n	3418b7c8 <_malloc_r+0xdc>
3418b7d0:	2300      	movs	r3, #0
3418b7d2:	6053      	str	r3, [r2, #4]
3418b7d4:	e7de      	b.n	3418b794 <_malloc_r+0xa8>
3418b7d6:	230c      	movs	r3, #12
3418b7d8:	4630      	mov	r0, r6
3418b7da:	6033      	str	r3, [r6, #0]
3418b7dc:	f000 f80c 	bl	3418b7f8 <__malloc_unlock>
3418b7e0:	e794      	b.n	3418b70c <_malloc_r+0x20>
3418b7e2:	6005      	str	r5, [r0, #0]
3418b7e4:	e7d6      	b.n	3418b794 <_malloc_r+0xa8>
3418b7e6:	bf00      	nop
3418b7e8:	341ca840 	.word	0x341ca840

3418b7ec <__malloc_lock>:
3418b7ec:	4801      	ldr	r0, [pc, #4]	@ (3418b7f4 <__malloc_lock+0x8>)
3418b7ee:	f7ff b914 	b.w	3418aa1a <__retarget_lock_acquire_recursive>
3418b7f2:	bf00      	nop
3418b7f4:	341ca838 	.word	0x341ca838

3418b7f8 <__malloc_unlock>:
3418b7f8:	4801      	ldr	r0, [pc, #4]	@ (3418b800 <__malloc_unlock+0x8>)
3418b7fa:	f7ff b90f 	b.w	3418aa1c <__retarget_lock_release_recursive>
3418b7fe:	bf00      	nop
3418b800:	341ca838 	.word	0x341ca838

3418b804 <_Balloc>:
3418b804:	b570      	push	{r4, r5, r6, lr}
3418b806:	69c4      	ldr	r4, [r0, #28]
3418b808:	4605      	mov	r5, r0
3418b80a:	460e      	mov	r6, r1
3418b80c:	b984      	cbnz	r4, 3418b830 <_Balloc+0x2c>
3418b80e:	2010      	movs	r0, #16
3418b810:	f7ff ff42 	bl	3418b698 <malloc>
3418b814:	4604      	mov	r4, r0
3418b816:	61e8      	str	r0, [r5, #28]
3418b818:	b928      	cbnz	r0, 3418b826 <_Balloc+0x22>
3418b81a:	4602      	mov	r2, r0
3418b81c:	4b16      	ldr	r3, [pc, #88]	@ (3418b878 <_Balloc+0x74>)
3418b81e:	216b      	movs	r1, #107	@ 0x6b
3418b820:	4816      	ldr	r0, [pc, #88]	@ (3418b87c <_Balloc+0x78>)
3418b822:	f000 fdf1 	bl	3418c408 <__assert_func>
3418b826:	2300      	movs	r3, #0
3418b828:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418b82c:	6003      	str	r3, [r0, #0]
3418b82e:	60c3      	str	r3, [r0, #12]
3418b830:	68e3      	ldr	r3, [r4, #12]
3418b832:	b953      	cbnz	r3, 3418b84a <_Balloc+0x46>
3418b834:	2221      	movs	r2, #33	@ 0x21
3418b836:	2104      	movs	r1, #4
3418b838:	4628      	mov	r0, r5
3418b83a:	f000 fe03 	bl	3418c444 <_calloc_r>
3418b83e:	69eb      	ldr	r3, [r5, #28]
3418b840:	60e0      	str	r0, [r4, #12]
3418b842:	68db      	ldr	r3, [r3, #12]
3418b844:	b90b      	cbnz	r3, 3418b84a <_Balloc+0x46>
3418b846:	2000      	movs	r0, #0
3418b848:	bd70      	pop	{r4, r5, r6, pc}
3418b84a:	f853 0026 	ldr.w	r0, [r3, r6, lsl #2]
3418b84e:	b130      	cbz	r0, 3418b85e <_Balloc+0x5a>
3418b850:	6802      	ldr	r2, [r0, #0]
3418b852:	f843 2026 	str.w	r2, [r3, r6, lsl #2]
3418b856:	2300      	movs	r3, #0
3418b858:	e9c0 3303 	strd	r3, r3, [r0, #12]
3418b85c:	e7f4      	b.n	3418b848 <_Balloc+0x44>
3418b85e:	2101      	movs	r1, #1
3418b860:	4628      	mov	r0, r5
3418b862:	fa01 f406 	lsl.w	r4, r1, r6
3418b866:	1d62      	adds	r2, r4, #5
3418b868:	0092      	lsls	r2, r2, #2
3418b86a:	f000 fdeb 	bl	3418c444 <_calloc_r>
3418b86e:	2800      	cmp	r0, #0
3418b870:	d0e9      	beq.n	3418b846 <_Balloc+0x42>
3418b872:	e9c0 6401 	strd	r6, r4, [r0, #4]
3418b876:	e7ee      	b.n	3418b856 <_Balloc+0x52>
3418b878:	3418efc1 	.word	0x3418efc1
3418b87c:	3418f041 	.word	0x3418f041

3418b880 <_Bfree>:
3418b880:	b570      	push	{r4, r5, r6, lr}
3418b882:	69c6      	ldr	r6, [r0, #28]
3418b884:	4605      	mov	r5, r0
3418b886:	460c      	mov	r4, r1
3418b888:	b976      	cbnz	r6, 3418b8a8 <_Bfree+0x28>
3418b88a:	2010      	movs	r0, #16
3418b88c:	f7ff ff04 	bl	3418b698 <malloc>
3418b890:	4602      	mov	r2, r0
3418b892:	61e8      	str	r0, [r5, #28]
3418b894:	b920      	cbnz	r0, 3418b8a0 <_Bfree+0x20>
3418b896:	4b09      	ldr	r3, [pc, #36]	@ (3418b8bc <_Bfree+0x3c>)
3418b898:	218f      	movs	r1, #143	@ 0x8f
3418b89a:	4809      	ldr	r0, [pc, #36]	@ (3418b8c0 <_Bfree+0x40>)
3418b89c:	f000 fdb4 	bl	3418c408 <__assert_func>
3418b8a0:	e9c0 6601 	strd	r6, r6, [r0, #4]
3418b8a4:	6006      	str	r6, [r0, #0]
3418b8a6:	60c6      	str	r6, [r0, #12]
3418b8a8:	b13c      	cbz	r4, 3418b8ba <_Bfree+0x3a>
3418b8aa:	69eb      	ldr	r3, [r5, #28]
3418b8ac:	6862      	ldr	r2, [r4, #4]
3418b8ae:	68db      	ldr	r3, [r3, #12]
3418b8b0:	f853 1022 	ldr.w	r1, [r3, r2, lsl #2]
3418b8b4:	6021      	str	r1, [r4, #0]
3418b8b6:	f843 4022 	str.w	r4, [r3, r2, lsl #2]
3418b8ba:	bd70      	pop	{r4, r5, r6, pc}
3418b8bc:	3418efc1 	.word	0x3418efc1
3418b8c0:	3418f041 	.word	0x3418f041

3418b8c4 <__multadd>:
3418b8c4:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418b8c8:	f101 0c14 	add.w	ip, r1, #20
3418b8cc:	4607      	mov	r7, r0
3418b8ce:	460c      	mov	r4, r1
3418b8d0:	461e      	mov	r6, r3
3418b8d2:	690d      	ldr	r5, [r1, #16]
3418b8d4:	2000      	movs	r0, #0
3418b8d6:	f8dc 3000 	ldr.w	r3, [ip]
3418b8da:	3001      	adds	r0, #1
3418b8dc:	b299      	uxth	r1, r3
3418b8de:	4285      	cmp	r5, r0
3418b8e0:	fb02 6101 	mla	r1, r2, r1, r6
3418b8e4:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418b8e8:	ea4f 4311 	mov.w	r3, r1, lsr #16
3418b8ec:	b289      	uxth	r1, r1
3418b8ee:	fb02 3306 	mla	r3, r2, r6, r3
3418b8f2:	eb01 4103 	add.w	r1, r1, r3, lsl #16
3418b8f6:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418b8fa:	f84c 1b04 	str.w	r1, [ip], #4
3418b8fe:	dcea      	bgt.n	3418b8d6 <__multadd+0x12>
3418b900:	b30e      	cbz	r6, 3418b946 <__multadd+0x82>
3418b902:	68a3      	ldr	r3, [r4, #8]
3418b904:	42ab      	cmp	r3, r5
3418b906:	dc19      	bgt.n	3418b93c <__multadd+0x78>
3418b908:	6861      	ldr	r1, [r4, #4]
3418b90a:	4638      	mov	r0, r7
3418b90c:	3101      	adds	r1, #1
3418b90e:	f7ff ff79 	bl	3418b804 <_Balloc>
3418b912:	4680      	mov	r8, r0
3418b914:	b928      	cbnz	r0, 3418b922 <__multadd+0x5e>
3418b916:	4602      	mov	r2, r0
3418b918:	4b0c      	ldr	r3, [pc, #48]	@ (3418b94c <__multadd+0x88>)
3418b91a:	21ba      	movs	r1, #186	@ 0xba
3418b91c:	480c      	ldr	r0, [pc, #48]	@ (3418b950 <__multadd+0x8c>)
3418b91e:	f000 fd73 	bl	3418c408 <__assert_func>
3418b922:	6922      	ldr	r2, [r4, #16]
3418b924:	f104 010c 	add.w	r1, r4, #12
3418b928:	300c      	adds	r0, #12
3418b92a:	3202      	adds	r2, #2
3418b92c:	0092      	lsls	r2, r2, #2
3418b92e:	f7ff f884 	bl	3418aa3a <memcpy>
3418b932:	4621      	mov	r1, r4
3418b934:	4644      	mov	r4, r8
3418b936:	4638      	mov	r0, r7
3418b938:	f7ff ffa2 	bl	3418b880 <_Bfree>
3418b93c:	eb04 0385 	add.w	r3, r4, r5, lsl #2
3418b940:	3501      	adds	r5, #1
3418b942:	615e      	str	r6, [r3, #20]
3418b944:	6125      	str	r5, [r4, #16]
3418b946:	4620      	mov	r0, r4
3418b948:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418b94c:	3418f030 	.word	0x3418f030
3418b950:	3418f041 	.word	0x3418f041

3418b954 <__hi0bits>:
3418b954:	f5b0 3f80 	cmp.w	r0, #65536	@ 0x10000
3418b958:	4603      	mov	r3, r0
3418b95a:	bf36      	itet	cc
3418b95c:	0403      	lslcc	r3, r0, #16
3418b95e:	2000      	movcs	r0, #0
3418b960:	2010      	movcc	r0, #16
3418b962:	f1b3 7f80 	cmp.w	r3, #16777216	@ 0x1000000
3418b966:	bf3c      	itt	cc
3418b968:	021b      	lslcc	r3, r3, #8
3418b96a:	3008      	addcc	r0, #8
3418b96c:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418b970:	bf3c      	itt	cc
3418b972:	011b      	lslcc	r3, r3, #4
3418b974:	3004      	addcc	r0, #4
3418b976:	f1b3 4f80 	cmp.w	r3, #1073741824	@ 0x40000000
3418b97a:	bf3c      	itt	cc
3418b97c:	009b      	lslcc	r3, r3, #2
3418b97e:	3002      	addcc	r0, #2
3418b980:	2b00      	cmp	r3, #0
3418b982:	db05      	blt.n	3418b990 <__hi0bits+0x3c>
3418b984:	f013 4f80 	tst.w	r3, #1073741824	@ 0x40000000
3418b988:	f100 0001 	add.w	r0, r0, #1
3418b98c:	bf08      	it	eq
3418b98e:	2020      	moveq	r0, #32
3418b990:	4770      	bx	lr

3418b992 <__lo0bits>:
3418b992:	6803      	ldr	r3, [r0, #0]
3418b994:	4602      	mov	r2, r0
3418b996:	f013 0007 	ands.w	r0, r3, #7
3418b99a:	d00b      	beq.n	3418b9b4 <__lo0bits+0x22>
3418b99c:	07d9      	lsls	r1, r3, #31
3418b99e:	d421      	bmi.n	3418b9e4 <__lo0bits+0x52>
3418b9a0:	0798      	lsls	r0, r3, #30
3418b9a2:	bf47      	ittee	mi
3418b9a4:	085b      	lsrmi	r3, r3, #1
3418b9a6:	2001      	movmi	r0, #1
3418b9a8:	089b      	lsrpl	r3, r3, #2
3418b9aa:	2002      	movpl	r0, #2
3418b9ac:	bf4c      	ite	mi
3418b9ae:	6013      	strmi	r3, [r2, #0]
3418b9b0:	6013      	strpl	r3, [r2, #0]
3418b9b2:	4770      	bx	lr
3418b9b4:	b299      	uxth	r1, r3
3418b9b6:	b909      	cbnz	r1, 3418b9bc <__lo0bits+0x2a>
3418b9b8:	0c1b      	lsrs	r3, r3, #16
3418b9ba:	2010      	movs	r0, #16
3418b9bc:	b2d9      	uxtb	r1, r3
3418b9be:	b909      	cbnz	r1, 3418b9c4 <__lo0bits+0x32>
3418b9c0:	3008      	adds	r0, #8
3418b9c2:	0a1b      	lsrs	r3, r3, #8
3418b9c4:	0719      	lsls	r1, r3, #28
3418b9c6:	bf04      	itt	eq
3418b9c8:	091b      	lsreq	r3, r3, #4
3418b9ca:	3004      	addeq	r0, #4
3418b9cc:	0799      	lsls	r1, r3, #30
3418b9ce:	bf04      	itt	eq
3418b9d0:	089b      	lsreq	r3, r3, #2
3418b9d2:	3002      	addeq	r0, #2
3418b9d4:	07d9      	lsls	r1, r3, #31
3418b9d6:	d403      	bmi.n	3418b9e0 <__lo0bits+0x4e>
3418b9d8:	085b      	lsrs	r3, r3, #1
3418b9da:	f100 0001 	add.w	r0, r0, #1
3418b9de:	d003      	beq.n	3418b9e8 <__lo0bits+0x56>
3418b9e0:	6013      	str	r3, [r2, #0]
3418b9e2:	4770      	bx	lr
3418b9e4:	2000      	movs	r0, #0
3418b9e6:	4770      	bx	lr
3418b9e8:	2020      	movs	r0, #32
3418b9ea:	4770      	bx	lr

3418b9ec <__i2b>:
3418b9ec:	b510      	push	{r4, lr}
3418b9ee:	460c      	mov	r4, r1
3418b9f0:	2101      	movs	r1, #1
3418b9f2:	f7ff ff07 	bl	3418b804 <_Balloc>
3418b9f6:	4602      	mov	r2, r0
3418b9f8:	b928      	cbnz	r0, 3418ba06 <__i2b+0x1a>
3418b9fa:	4b05      	ldr	r3, [pc, #20]	@ (3418ba10 <__i2b+0x24>)
3418b9fc:	f240 1145 	movw	r1, #325	@ 0x145
3418ba00:	4804      	ldr	r0, [pc, #16]	@ (3418ba14 <__i2b+0x28>)
3418ba02:	f000 fd01 	bl	3418c408 <__assert_func>
3418ba06:	2301      	movs	r3, #1
3418ba08:	6144      	str	r4, [r0, #20]
3418ba0a:	6103      	str	r3, [r0, #16]
3418ba0c:	bd10      	pop	{r4, pc}
3418ba0e:	bf00      	nop
3418ba10:	3418f030 	.word	0x3418f030
3418ba14:	3418f041 	.word	0x3418f041

3418ba18 <__multiply>:
3418ba18:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418ba1c:	f8d1 9010 	ldr.w	r9, [r1, #16]
3418ba20:	b085      	sub	sp, #20
3418ba22:	f8d2 a010 	ldr.w	sl, [r2, #16]
3418ba26:	4688      	mov	r8, r1
3418ba28:	4614      	mov	r4, r2
3418ba2a:	45d1      	cmp	r9, sl
3418ba2c:	db04      	blt.n	3418ba38 <__multiply+0x20>
3418ba2e:	4653      	mov	r3, sl
3418ba30:	460c      	mov	r4, r1
3418ba32:	46ca      	mov	sl, r9
3418ba34:	4690      	mov	r8, r2
3418ba36:	4699      	mov	r9, r3
3418ba38:	eb0a 0609 	add.w	r6, sl, r9
3418ba3c:	68a3      	ldr	r3, [r4, #8]
3418ba3e:	6861      	ldr	r1, [r4, #4]
3418ba40:	42b3      	cmp	r3, r6
3418ba42:	bfb8      	it	lt
3418ba44:	3101      	addlt	r1, #1
3418ba46:	f7ff fedd 	bl	3418b804 <_Balloc>
3418ba4a:	b930      	cbnz	r0, 3418ba5a <__multiply+0x42>
3418ba4c:	4602      	mov	r2, r0
3418ba4e:	4b45      	ldr	r3, [pc, #276]	@ (3418bb64 <__multiply+0x14c>)
3418ba50:	f44f 71b1 	mov.w	r1, #354	@ 0x162
3418ba54:	4844      	ldr	r0, [pc, #272]	@ (3418bb68 <__multiply+0x150>)
3418ba56:	f000 fcd7 	bl	3418c408 <__assert_func>
3418ba5a:	f100 0514 	add.w	r5, r0, #20
3418ba5e:	2200      	movs	r2, #0
3418ba60:	eb05 0786 	add.w	r7, r5, r6, lsl #2
3418ba64:	462b      	mov	r3, r5
3418ba66:	42bb      	cmp	r3, r7
3418ba68:	d31f      	bcc.n	3418baaa <__multiply+0x92>
3418ba6a:	f104 0c14 	add.w	ip, r4, #20
3418ba6e:	f108 0114 	add.w	r1, r8, #20
3418ba72:	eb0c 038a 	add.w	r3, ip, sl, lsl #2
3418ba76:	eb01 0289 	add.w	r2, r1, r9, lsl #2
3418ba7a:	9202      	str	r2, [sp, #8]
3418ba7c:	1b1a      	subs	r2, r3, r4
3418ba7e:	3415      	adds	r4, #21
3418ba80:	3a15      	subs	r2, #21
3418ba82:	f022 0203 	bic.w	r2, r2, #3
3418ba86:	429c      	cmp	r4, r3
3418ba88:	bf88      	it	hi
3418ba8a:	2200      	movhi	r2, #0
3418ba8c:	9201      	str	r2, [sp, #4]
3418ba8e:	9a02      	ldr	r2, [sp, #8]
3418ba90:	9103      	str	r1, [sp, #12]
3418ba92:	428a      	cmp	r2, r1
3418ba94:	d80c      	bhi.n	3418bab0 <__multiply+0x98>
3418ba96:	2e00      	cmp	r6, #0
3418ba98:	dd03      	ble.n	3418baa2 <__multiply+0x8a>
3418ba9a:	f857 3d04 	ldr.w	r3, [r7, #-4]!
3418ba9e:	2b00      	cmp	r3, #0
3418baa0:	d05d      	beq.n	3418bb5e <__multiply+0x146>
3418baa2:	6106      	str	r6, [r0, #16]
3418baa4:	b005      	add	sp, #20
3418baa6:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418baaa:	f843 2b04 	str.w	r2, [r3], #4
3418baae:	e7da      	b.n	3418ba66 <__multiply+0x4e>
3418bab0:	f8b1 a000 	ldrh.w	sl, [r1]
3418bab4:	f1ba 0f00 	cmp.w	sl, #0
3418bab8:	d024      	beq.n	3418bb04 <__multiply+0xec>
3418baba:	46e0      	mov	r8, ip
3418babc:	46a9      	mov	r9, r5
3418babe:	f04f 0e00 	mov.w	lr, #0
3418bac2:	f858 2b04 	ldr.w	r2, [r8], #4
3418bac6:	f8d9 4000 	ldr.w	r4, [r9]
3418baca:	fa1f fb82 	uxth.w	fp, r2
3418bace:	4543      	cmp	r3, r8
3418bad0:	b2a4      	uxth	r4, r4
3418bad2:	fb0a 440b 	mla	r4, sl, fp, r4
3418bad6:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418bada:	f8d9 2000 	ldr.w	r2, [r9]
3418bade:	4474      	add	r4, lr
3418bae0:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418bae4:	fb0a e20b 	mla	r2, sl, fp, lr
3418bae8:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418baec:	b2a4      	uxth	r4, r4
3418baee:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418baf2:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
3418baf6:	f849 4b04 	str.w	r4, [r9], #4
3418bafa:	d8e2      	bhi.n	3418bac2 <__multiply+0xaa>
3418bafc:	9a01      	ldr	r2, [sp, #4]
3418bafe:	18aa      	adds	r2, r5, r2
3418bb00:	f8c2 e004 	str.w	lr, [r2, #4]
3418bb04:	9a03      	ldr	r2, [sp, #12]
3418bb06:	3104      	adds	r1, #4
3418bb08:	f8b2 8002 	ldrh.w	r8, [r2, #2]
3418bb0c:	f1b8 0f00 	cmp.w	r8, #0
3418bb10:	d023      	beq.n	3418bb5a <__multiply+0x142>
3418bb12:	682a      	ldr	r2, [r5, #0]
3418bb14:	46e6      	mov	lr, ip
3418bb16:	46aa      	mov	sl, r5
3418bb18:	f04f 0b00 	mov.w	fp, #0
3418bb1c:	4691      	mov	r9, r2
3418bb1e:	f8be 4000 	ldrh.w	r4, [lr]
3418bb22:	b292      	uxth	r2, r2
3418bb24:	fb08 b404 	mla	r4, r8, r4, fp
3418bb28:	eb04 4419 	add.w	r4, r4, r9, lsr #16
3418bb2c:	ea42 4204 	orr.w	r2, r2, r4, lsl #16
3418bb30:	f84a 2b04 	str.w	r2, [sl], #4
3418bb34:	f85e 2b04 	ldr.w	r2, [lr], #4
3418bb38:	f8da 9000 	ldr.w	r9, [sl]
3418bb3c:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418bb40:	4573      	cmp	r3, lr
3418bb42:	fa1f f289 	uxth.w	r2, r9
3418bb46:	fb08 220b 	mla	r2, r8, fp, r2
3418bb4a:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418bb4e:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418bb52:	d8e4      	bhi.n	3418bb1e <__multiply+0x106>
3418bb54:	9c01      	ldr	r4, [sp, #4]
3418bb56:	192c      	adds	r4, r5, r4
3418bb58:	6062      	str	r2, [r4, #4]
3418bb5a:	3504      	adds	r5, #4
3418bb5c:	e797      	b.n	3418ba8e <__multiply+0x76>
3418bb5e:	3e01      	subs	r6, #1
3418bb60:	e799      	b.n	3418ba96 <__multiply+0x7e>
3418bb62:	bf00      	nop
3418bb64:	3418f030 	.word	0x3418f030
3418bb68:	3418f041 	.word	0x3418f041

3418bb6c <__pow5mult>:
3418bb6c:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418bb70:	4617      	mov	r7, r2
3418bb72:	f012 0203 	ands.w	r2, r2, #3
3418bb76:	4680      	mov	r8, r0
3418bb78:	460d      	mov	r5, r1
3418bb7a:	d007      	beq.n	3418bb8c <__pow5mult+0x20>
3418bb7c:	3a01      	subs	r2, #1
3418bb7e:	4c26      	ldr	r4, [pc, #152]	@ (3418bc18 <__pow5mult+0xac>)
3418bb80:	2300      	movs	r3, #0
3418bb82:	f854 2022 	ldr.w	r2, [r4, r2, lsl #2]
3418bb86:	f7ff fe9d 	bl	3418b8c4 <__multadd>
3418bb8a:	4605      	mov	r5, r0
3418bb8c:	10bf      	asrs	r7, r7, #2
3418bb8e:	d03f      	beq.n	3418bc10 <__pow5mult+0xa4>
3418bb90:	f8d8 401c 	ldr.w	r4, [r8, #28]
3418bb94:	b994      	cbnz	r4, 3418bbbc <__pow5mult+0x50>
3418bb96:	2010      	movs	r0, #16
3418bb98:	f7ff fd7e 	bl	3418b698 <malloc>
3418bb9c:	4604      	mov	r4, r0
3418bb9e:	f8c8 001c 	str.w	r0, [r8, #28]
3418bba2:	b930      	cbnz	r0, 3418bbb2 <__pow5mult+0x46>
3418bba4:	4602      	mov	r2, r0
3418bba6:	4b1d      	ldr	r3, [pc, #116]	@ (3418bc1c <__pow5mult+0xb0>)
3418bba8:	f240 11b3 	movw	r1, #435	@ 0x1b3
3418bbac:	481c      	ldr	r0, [pc, #112]	@ (3418bc20 <__pow5mult+0xb4>)
3418bbae:	f000 fc2b 	bl	3418c408 <__assert_func>
3418bbb2:	2300      	movs	r3, #0
3418bbb4:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418bbb8:	6003      	str	r3, [r0, #0]
3418bbba:	60c3      	str	r3, [r0, #12]
3418bbbc:	68a6      	ldr	r6, [r4, #8]
3418bbbe:	b946      	cbnz	r6, 3418bbd2 <__pow5mult+0x66>
3418bbc0:	f240 2171 	movw	r1, #625	@ 0x271
3418bbc4:	4640      	mov	r0, r8
3418bbc6:	f7ff ff11 	bl	3418b9ec <__i2b>
3418bbca:	2300      	movs	r3, #0
3418bbcc:	4606      	mov	r6, r0
3418bbce:	60a0      	str	r0, [r4, #8]
3418bbd0:	6003      	str	r3, [r0, #0]
3418bbd2:	462c      	mov	r4, r5
3418bbd4:	f04f 0900 	mov.w	r9, #0
3418bbd8:	f007 0301 	and.w	r3, r7, #1
3418bbdc:	107f      	asrs	r7, r7, #1
3418bbde:	b153      	cbz	r3, 3418bbf6 <__pow5mult+0x8a>
3418bbe0:	4629      	mov	r1, r5
3418bbe2:	4632      	mov	r2, r6
3418bbe4:	4640      	mov	r0, r8
3418bbe6:	f7ff ff17 	bl	3418ba18 <__multiply>
3418bbea:	4621      	mov	r1, r4
3418bbec:	4605      	mov	r5, r0
3418bbee:	4640      	mov	r0, r8
3418bbf0:	f7ff fe46 	bl	3418b880 <_Bfree>
3418bbf4:	b167      	cbz	r7, 3418bc10 <__pow5mult+0xa4>
3418bbf6:	6830      	ldr	r0, [r6, #0]
3418bbf8:	b938      	cbnz	r0, 3418bc0a <__pow5mult+0x9e>
3418bbfa:	4632      	mov	r2, r6
3418bbfc:	4631      	mov	r1, r6
3418bbfe:	4640      	mov	r0, r8
3418bc00:	f7ff ff0a 	bl	3418ba18 <__multiply>
3418bc04:	6030      	str	r0, [r6, #0]
3418bc06:	f8c0 9000 	str.w	r9, [r0]
3418bc0a:	4606      	mov	r6, r0
3418bc0c:	462c      	mov	r4, r5
3418bc0e:	e7e3      	b.n	3418bbd8 <__pow5mult+0x6c>
3418bc10:	4628      	mov	r0, r5
3418bc12:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418bc16:	bf00      	nop
3418bc18:	3418f0f4 	.word	0x3418f0f4
3418bc1c:	3418efc1 	.word	0x3418efc1
3418bc20:	3418f041 	.word	0x3418f041

3418bc24 <__lshift>:
3418bc24:	e92d 4ff8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418bc28:	460c      	mov	r4, r1
3418bc2a:	4607      	mov	r7, r0
3418bc2c:	4615      	mov	r5, r2
3418bc2e:	ea4f 1a62 	mov.w	sl, r2, asr #5
3418bc32:	6923      	ldr	r3, [r4, #16]
3418bc34:	6849      	ldr	r1, [r1, #4]
3418bc36:	eb03 1862 	add.w	r8, r3, r2, asr #5
3418bc3a:	68a3      	ldr	r3, [r4, #8]
3418bc3c:	f108 0901 	add.w	r9, r8, #1
3418bc40:	454b      	cmp	r3, r9
3418bc42:	db0b      	blt.n	3418bc5c <__lshift+0x38>
3418bc44:	4638      	mov	r0, r7
3418bc46:	f7ff fddd 	bl	3418b804 <_Balloc>
3418bc4a:	4606      	mov	r6, r0
3418bc4c:	b948      	cbnz	r0, 3418bc62 <__lshift+0x3e>
3418bc4e:	4602      	mov	r2, r0
3418bc50:	4b28      	ldr	r3, [pc, #160]	@ (3418bcf4 <__lshift+0xd0>)
3418bc52:	f44f 71ef 	mov.w	r1, #478	@ 0x1de
3418bc56:	4828      	ldr	r0, [pc, #160]	@ (3418bcf8 <__lshift+0xd4>)
3418bc58:	f000 fbd6 	bl	3418c408 <__assert_func>
3418bc5c:	3101      	adds	r1, #1
3418bc5e:	005b      	lsls	r3, r3, #1
3418bc60:	e7ee      	b.n	3418bc40 <__lshift+0x1c>
3418bc62:	2300      	movs	r3, #0
3418bc64:	f100 0c14 	add.w	ip, r0, #20
3418bc68:	f100 0210 	add.w	r2, r0, #16
3418bc6c:	4619      	mov	r1, r3
3418bc6e:	4553      	cmp	r3, sl
3418bc70:	db34      	blt.n	3418bcdc <__lshift+0xb8>
3418bc72:	ea2a 7aea 	bic.w	sl, sl, sl, asr #31
3418bc76:	f104 0314 	add.w	r3, r4, #20
3418bc7a:	6922      	ldr	r2, [r4, #16]
3418bc7c:	f015 0e1f 	ands.w	lr, r5, #31
3418bc80:	eb0c 0c8a 	add.w	ip, ip, sl, lsl #2
3418bc84:	eb03 0282 	add.w	r2, r3, r2, lsl #2
3418bc88:	4661      	mov	r1, ip
3418bc8a:	d02b      	beq.n	3418bce4 <__lshift+0xc0>
3418bc8c:	f1ce 0a20 	rsb	sl, lr, #32
3418bc90:	2500      	movs	r5, #0
3418bc92:	6818      	ldr	r0, [r3, #0]
3418bc94:	468b      	mov	fp, r1
3418bc96:	3104      	adds	r1, #4
3418bc98:	fa00 f00e 	lsl.w	r0, r0, lr
3418bc9c:	4328      	orrs	r0, r5
3418bc9e:	f8cb 0000 	str.w	r0, [fp]
3418bca2:	f853 5b04 	ldr.w	r5, [r3], #4
3418bca6:	429a      	cmp	r2, r3
3418bca8:	fa25 f50a 	lsr.w	r5, r5, sl
3418bcac:	d8f1      	bhi.n	3418bc92 <__lshift+0x6e>
3418bcae:	1b13      	subs	r3, r2, r4
3418bcb0:	f104 0115 	add.w	r1, r4, #21
3418bcb4:	3b15      	subs	r3, #21
3418bcb6:	f023 0303 	bic.w	r3, r3, #3
3418bcba:	428a      	cmp	r2, r1
3418bcbc:	bf38      	it	cc
3418bcbe:	2300      	movcc	r3, #0
3418bcc0:	449c      	add	ip, r3
3418bcc2:	f8cc 5004 	str.w	r5, [ip, #4]
3418bcc6:	b905      	cbnz	r5, 3418bcca <__lshift+0xa6>
3418bcc8:	46c1      	mov	r9, r8
3418bcca:	4638      	mov	r0, r7
3418bccc:	4621      	mov	r1, r4
3418bcce:	f8c6 9010 	str.w	r9, [r6, #16]
3418bcd2:	f7ff fdd5 	bl	3418b880 <_Bfree>
3418bcd6:	4630      	mov	r0, r6
3418bcd8:	e8bd 8ff8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418bcdc:	3301      	adds	r3, #1
3418bcde:	f842 1f04 	str.w	r1, [r2, #4]!
3418bce2:	e7c4      	b.n	3418bc6e <__lshift+0x4a>
3418bce4:	f853 5b04 	ldr.w	r5, [r3], #4
3418bce8:	3104      	adds	r1, #4
3418bcea:	429a      	cmp	r2, r3
3418bcec:	f841 5c04 	str.w	r5, [r1, #-4]
3418bcf0:	d8f8      	bhi.n	3418bce4 <__lshift+0xc0>
3418bcf2:	e7e9      	b.n	3418bcc8 <__lshift+0xa4>
3418bcf4:	3418f030 	.word	0x3418f030
3418bcf8:	3418f041 	.word	0x3418f041

3418bcfc <__mcmp>:
3418bcfc:	4603      	mov	r3, r0
3418bcfe:	690a      	ldr	r2, [r1, #16]
3418bd00:	6900      	ldr	r0, [r0, #16]
3418bd02:	1a80      	subs	r0, r0, r2
3418bd04:	b530      	push	{r4, r5, lr}
3418bd06:	d10e      	bne.n	3418bd26 <__mcmp+0x2a>
3418bd08:	3314      	adds	r3, #20
3418bd0a:	3114      	adds	r1, #20
3418bd0c:	eb03 0482 	add.w	r4, r3, r2, lsl #2
3418bd10:	eb01 0182 	add.w	r1, r1, r2, lsl #2
3418bd14:	f854 5d04 	ldr.w	r5, [r4, #-4]!
3418bd18:	f851 2d04 	ldr.w	r2, [r1, #-4]!
3418bd1c:	4295      	cmp	r5, r2
3418bd1e:	d003      	beq.n	3418bd28 <__mcmp+0x2c>
3418bd20:	d205      	bcs.n	3418bd2e <__mcmp+0x32>
3418bd22:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418bd26:	bd30      	pop	{r4, r5, pc}
3418bd28:	42a3      	cmp	r3, r4
3418bd2a:	d3f3      	bcc.n	3418bd14 <__mcmp+0x18>
3418bd2c:	e7fb      	b.n	3418bd26 <__mcmp+0x2a>
3418bd2e:	2001      	movs	r0, #1
3418bd30:	e7f9      	b.n	3418bd26 <__mcmp+0x2a>
	...

3418bd34 <__mdiff>:
3418bd34:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418bd38:	468a      	mov	sl, r1
3418bd3a:	4606      	mov	r6, r0
3418bd3c:	4611      	mov	r1, r2
3418bd3e:	4614      	mov	r4, r2
3418bd40:	4650      	mov	r0, sl
3418bd42:	f7ff ffdb 	bl	3418bcfc <__mcmp>
3418bd46:	1e05      	subs	r5, r0, #0
3418bd48:	d112      	bne.n	3418bd70 <__mdiff+0x3c>
3418bd4a:	4629      	mov	r1, r5
3418bd4c:	4630      	mov	r0, r6
3418bd4e:	f7ff fd59 	bl	3418b804 <_Balloc>
3418bd52:	4602      	mov	r2, r0
3418bd54:	b928      	cbnz	r0, 3418bd62 <__mdiff+0x2e>
3418bd56:	4b43      	ldr	r3, [pc, #268]	@ (3418be64 <__mdiff+0x130>)
3418bd58:	f240 2137 	movw	r1, #567	@ 0x237
3418bd5c:	4842      	ldr	r0, [pc, #264]	@ (3418be68 <__mdiff+0x134>)
3418bd5e:	f000 fb53 	bl	3418c408 <__assert_func>
3418bd62:	2301      	movs	r3, #1
3418bd64:	e9c0 3504 	strd	r3, r5, [r0, #16]
3418bd68:	4610      	mov	r0, r2
3418bd6a:	b003      	add	sp, #12
3418bd6c:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418bd70:	bfbc      	itt	lt
3418bd72:	4653      	movlt	r3, sl
3418bd74:	46a2      	movlt	sl, r4
3418bd76:	4630      	mov	r0, r6
3418bd78:	bfb8      	it	lt
3418bd7a:	2501      	movlt	r5, #1
3418bd7c:	f8da 1004 	ldr.w	r1, [sl, #4]
3418bd80:	bfb4      	ite	lt
3418bd82:	461c      	movlt	r4, r3
3418bd84:	2500      	movge	r5, #0
3418bd86:	f7ff fd3d 	bl	3418b804 <_Balloc>
3418bd8a:	4602      	mov	r2, r0
3418bd8c:	b918      	cbnz	r0, 3418bd96 <__mdiff+0x62>
3418bd8e:	4b35      	ldr	r3, [pc, #212]	@ (3418be64 <__mdiff+0x130>)
3418bd90:	f240 2145 	movw	r1, #581	@ 0x245
3418bd94:	e7e2      	b.n	3418bd5c <__mdiff+0x28>
3418bd96:	f8da 7010 	ldr.w	r7, [sl, #16]
3418bd9a:	f10a 0914 	add.w	r9, sl, #20
3418bd9e:	f104 0e14 	add.w	lr, r4, #20
3418bda2:	6926      	ldr	r6, [r4, #16]
3418bda4:	60c5      	str	r5, [r0, #12]
3418bda6:	f100 0514 	add.w	r5, r0, #20
3418bdaa:	f10a 0310 	add.w	r3, sl, #16
3418bdae:	eb09 0887 	add.w	r8, r9, r7, lsl #2
3418bdb2:	eb0e 0686 	add.w	r6, lr, r6, lsl #2
3418bdb6:	46ab      	mov	fp, r5
3418bdb8:	f04f 0c00 	mov.w	ip, #0
3418bdbc:	9301      	str	r3, [sp, #4]
3418bdbe:	9b01      	ldr	r3, [sp, #4]
3418bdc0:	f85e 0b04 	ldr.w	r0, [lr], #4
3418bdc4:	f853 af04 	ldr.w	sl, [r3, #4]!
3418bdc8:	4576      	cmp	r6, lr
3418bdca:	9301      	str	r3, [sp, #4]
3418bdcc:	fa1f f38a 	uxth.w	r3, sl
3418bdd0:	4619      	mov	r1, r3
3418bdd2:	b283      	uxth	r3, r0
3418bdd4:	ea4f 4010 	mov.w	r0, r0, lsr #16
3418bdd8:	eba1 0303 	sub.w	r3, r1, r3
3418bddc:	ebc0 401a 	rsb	r0, r0, sl, lsr #16
3418bde0:	4463      	add	r3, ip
3418bde2:	eb00 4023 	add.w	r0, r0, r3, asr #16
3418bde6:	b29b      	uxth	r3, r3
3418bde8:	ea4f 4c20 	mov.w	ip, r0, asr #16
3418bdec:	ea43 4300 	orr.w	r3, r3, r0, lsl #16
3418bdf0:	f84b 3b04 	str.w	r3, [fp], #4
3418bdf4:	d8e3      	bhi.n	3418bdbe <__mdiff+0x8a>
3418bdf6:	1b33      	subs	r3, r6, r4
3418bdf8:	3415      	adds	r4, #21
3418bdfa:	3b15      	subs	r3, #21
3418bdfc:	f023 0303 	bic.w	r3, r3, #3
3418be00:	42a6      	cmp	r6, r4
3418be02:	bf38      	it	cc
3418be04:	2300      	movcc	r3, #0
3418be06:	18e8      	adds	r0, r5, r3
3418be08:	444b      	add	r3, r9
3418be0a:	eba5 0509 	sub.w	r5, r5, r9
3418be0e:	1d1c      	adds	r4, r3, #4
3418be10:	3004      	adds	r0, #4
3418be12:	4626      	mov	r6, r4
3418be14:	4546      	cmp	r6, r8
3418be16:	eb06 0e05 	add.w	lr, r6, r5
3418be1a:	d30e      	bcc.n	3418be3a <__mdiff+0x106>
3418be1c:	f108 0103 	add.w	r1, r8, #3
3418be20:	3301      	adds	r3, #1
3418be22:	1b09      	subs	r1, r1, r4
3418be24:	f021 0103 	bic.w	r1, r1, #3
3418be28:	4598      	cmp	r8, r3
3418be2a:	bf38      	it	cc
3418be2c:	2100      	movcc	r1, #0
3418be2e:	4401      	add	r1, r0
3418be30:	f851 3d04 	ldr.w	r3, [r1, #-4]!
3418be34:	b1a3      	cbz	r3, 3418be60 <__mdiff+0x12c>
3418be36:	6117      	str	r7, [r2, #16]
3418be38:	e796      	b.n	3418bd68 <__mdiff+0x34>
3418be3a:	f856 1b04 	ldr.w	r1, [r6], #4
3418be3e:	46e2      	mov	sl, ip
3418be40:	fa1f fc81 	uxth.w	ip, r1
3418be44:	ea4f 4911 	mov.w	r9, r1, lsr #16
3418be48:	4451      	add	r1, sl
3418be4a:	44d4      	add	ip, sl
3418be4c:	b289      	uxth	r1, r1
3418be4e:	eb09 492c 	add.w	r9, r9, ip, asr #16
3418be52:	ea41 4109 	orr.w	r1, r1, r9, lsl #16
3418be56:	ea4f 4c29 	mov.w	ip, r9, asr #16
3418be5a:	f8ce 1000 	str.w	r1, [lr]
3418be5e:	e7d9      	b.n	3418be14 <__mdiff+0xe0>
3418be60:	3f01      	subs	r7, #1
3418be62:	e7e5      	b.n	3418be30 <__mdiff+0xfc>
3418be64:	3418f030 	.word	0x3418f030
3418be68:	3418f041 	.word	0x3418f041

3418be6c <__d2b>:
3418be6c:	e92d 43f7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, lr}
3418be70:	460f      	mov	r7, r1
3418be72:	2101      	movs	r1, #1
3418be74:	4616      	mov	r6, r2
3418be76:	ec59 8b10 	vmov	r8, r9, d0
3418be7a:	f7ff fcc3 	bl	3418b804 <_Balloc>
3418be7e:	4604      	mov	r4, r0
3418be80:	b930      	cbnz	r0, 3418be90 <__d2b+0x24>
3418be82:	4602      	mov	r2, r0
3418be84:	4b23      	ldr	r3, [pc, #140]	@ (3418bf14 <__d2b+0xa8>)
3418be86:	f240 310f 	movw	r1, #783	@ 0x30f
3418be8a:	4823      	ldr	r0, [pc, #140]	@ (3418bf18 <__d2b+0xac>)
3418be8c:	f000 fabc 	bl	3418c408 <__assert_func>
3418be90:	f3c9 550a 	ubfx	r5, r9, #20, #11
3418be94:	f3c9 0313 	ubfx	r3, r9, #0, #20
3418be98:	b10d      	cbz	r5, 3418be9e <__d2b+0x32>
3418be9a:	f443 1380 	orr.w	r3, r3, #1048576	@ 0x100000
3418be9e:	9301      	str	r3, [sp, #4]
3418bea0:	f1b8 0300 	subs.w	r3, r8, #0
3418bea4:	d023      	beq.n	3418beee <__d2b+0x82>
3418bea6:	4668      	mov	r0, sp
3418bea8:	9300      	str	r3, [sp, #0]
3418beaa:	f7ff fd72 	bl	3418b992 <__lo0bits>
3418beae:	9900      	ldr	r1, [sp, #0]
3418beb0:	b1d8      	cbz	r0, 3418beea <__d2b+0x7e>
3418beb2:	9a01      	ldr	r2, [sp, #4]
3418beb4:	f1c0 0320 	rsb	r3, r0, #32
3418beb8:	fa02 f303 	lsl.w	r3, r2, r3
3418bebc:	40c2      	lsrs	r2, r0
3418bebe:	430b      	orrs	r3, r1
3418bec0:	9201      	str	r2, [sp, #4]
3418bec2:	6163      	str	r3, [r4, #20]
3418bec4:	9b01      	ldr	r3, [sp, #4]
3418bec6:	2b00      	cmp	r3, #0
3418bec8:	61a3      	str	r3, [r4, #24]
3418beca:	bf0c      	ite	eq
3418becc:	2201      	moveq	r2, #1
3418bece:	2202      	movne	r2, #2
3418bed0:	6122      	str	r2, [r4, #16]
3418bed2:	b1a5      	cbz	r5, 3418befe <__d2b+0x92>
3418bed4:	f2a5 4533 	subw	r5, r5, #1075	@ 0x433
3418bed8:	4405      	add	r5, r0
3418beda:	f1c0 0035 	rsb	r0, r0, #53	@ 0x35
3418bede:	603d      	str	r5, [r7, #0]
3418bee0:	6030      	str	r0, [r6, #0]
3418bee2:	4620      	mov	r0, r4
3418bee4:	b003      	add	sp, #12
3418bee6:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418beea:	6161      	str	r1, [r4, #20]
3418beec:	e7ea      	b.n	3418bec4 <__d2b+0x58>
3418beee:	a801      	add	r0, sp, #4
3418bef0:	f7ff fd4f 	bl	3418b992 <__lo0bits>
3418bef4:	9b01      	ldr	r3, [sp, #4]
3418bef6:	3020      	adds	r0, #32
3418bef8:	2201      	movs	r2, #1
3418befa:	6163      	str	r3, [r4, #20]
3418befc:	e7e8      	b.n	3418bed0 <__d2b+0x64>
3418befe:	f2a0 4032 	subw	r0, r0, #1074	@ 0x432
3418bf02:	eb04 0382 	add.w	r3, r4, r2, lsl #2
3418bf06:	6038      	str	r0, [r7, #0]
3418bf08:	6918      	ldr	r0, [r3, #16]
3418bf0a:	f7ff fd23 	bl	3418b954 <__hi0bits>
3418bf0e:	ebc0 1042 	rsb	r0, r0, r2, lsl #5
3418bf12:	e7e5      	b.n	3418bee0 <__d2b+0x74>
3418bf14:	3418f030 	.word	0x3418f030
3418bf18:	3418f041 	.word	0x3418f041

3418bf1c <__sfputc_r>:
3418bf1c:	6893      	ldr	r3, [r2, #8]
3418bf1e:	3b01      	subs	r3, #1
3418bf20:	2b00      	cmp	r3, #0
3418bf22:	b410      	push	{r4}
3418bf24:	6093      	str	r3, [r2, #8]
3418bf26:	da08      	bge.n	3418bf3a <__sfputc_r+0x1e>
3418bf28:	6994      	ldr	r4, [r2, #24]
3418bf2a:	42a3      	cmp	r3, r4
3418bf2c:	db01      	blt.n	3418bf32 <__sfputc_r+0x16>
3418bf2e:	290a      	cmp	r1, #10
3418bf30:	d103      	bne.n	3418bf3a <__sfputc_r+0x1e>
3418bf32:	f85d 4b04 	ldr.w	r4, [sp], #4
3418bf36:	f7fe bc61 	b.w	3418a7fc <__swbuf_r>
3418bf3a:	6813      	ldr	r3, [r2, #0]
3418bf3c:	1c58      	adds	r0, r3, #1
3418bf3e:	6010      	str	r0, [r2, #0]
3418bf40:	4608      	mov	r0, r1
3418bf42:	7019      	strb	r1, [r3, #0]
3418bf44:	f85d 4b04 	ldr.w	r4, [sp], #4
3418bf48:	4770      	bx	lr

3418bf4a <__sfputs_r>:
3418bf4a:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418bf4c:	4606      	mov	r6, r0
3418bf4e:	460f      	mov	r7, r1
3418bf50:	4614      	mov	r4, r2
3418bf52:	18d5      	adds	r5, r2, r3
3418bf54:	42ac      	cmp	r4, r5
3418bf56:	d101      	bne.n	3418bf5c <__sfputs_r+0x12>
3418bf58:	2000      	movs	r0, #0
3418bf5a:	e007      	b.n	3418bf6c <__sfputs_r+0x22>
3418bf5c:	463a      	mov	r2, r7
3418bf5e:	f814 1b01 	ldrb.w	r1, [r4], #1
3418bf62:	4630      	mov	r0, r6
3418bf64:	f7ff ffda 	bl	3418bf1c <__sfputc_r>
3418bf68:	1c43      	adds	r3, r0, #1
3418bf6a:	d1f3      	bne.n	3418bf54 <__sfputs_r+0xa>
3418bf6c:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
	...

3418bf70 <_vfiprintf_r>:
3418bf70:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
3418bf74:	460d      	mov	r5, r1
3418bf76:	b09c      	sub	sp, #112	@ 0x70
3418bf78:	4614      	mov	r4, r2
3418bf7a:	461f      	mov	r7, r3
3418bf7c:	4606      	mov	r6, r0
3418bf7e:	b118      	cbz	r0, 3418bf88 <_vfiprintf_r+0x18>
3418bf80:	6a03      	ldr	r3, [r0, #32]
3418bf82:	b90b      	cbnz	r3, 3418bf88 <_vfiprintf_r+0x18>
3418bf84:	f7fe fb50 	bl	3418a628 <__sinit>
3418bf88:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418bf8a:	07d9      	lsls	r1, r3, #31
3418bf8c:	d405      	bmi.n	3418bf9a <_vfiprintf_r+0x2a>
3418bf8e:	89ab      	ldrh	r3, [r5, #12]
3418bf90:	059a      	lsls	r2, r3, #22
3418bf92:	d402      	bmi.n	3418bf9a <_vfiprintf_r+0x2a>
3418bf94:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418bf96:	f7fe fd40 	bl	3418aa1a <__retarget_lock_acquire_recursive>
3418bf9a:	89ab      	ldrh	r3, [r5, #12]
3418bf9c:	071b      	lsls	r3, r3, #28
3418bf9e:	d501      	bpl.n	3418bfa4 <_vfiprintf_r+0x34>
3418bfa0:	692b      	ldr	r3, [r5, #16]
3418bfa2:	b99b      	cbnz	r3, 3418bfcc <_vfiprintf_r+0x5c>
3418bfa4:	4629      	mov	r1, r5
3418bfa6:	4630      	mov	r0, r6
3418bfa8:	f7fe fc66 	bl	3418a878 <__swsetup_r>
3418bfac:	b170      	cbz	r0, 3418bfcc <_vfiprintf_r+0x5c>
3418bfae:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418bfb0:	07dc      	lsls	r4, r3, #31
3418bfb2:	d504      	bpl.n	3418bfbe <_vfiprintf_r+0x4e>
3418bfb4:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418bfb8:	b01c      	add	sp, #112	@ 0x70
3418bfba:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418bfbe:	89ab      	ldrh	r3, [r5, #12]
3418bfc0:	0598      	lsls	r0, r3, #22
3418bfc2:	d4f7      	bmi.n	3418bfb4 <_vfiprintf_r+0x44>
3418bfc4:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418bfc6:	f7fe fd29 	bl	3418aa1c <__retarget_lock_release_recursive>
3418bfca:	e7f3      	b.n	3418bfb4 <_vfiprintf_r+0x44>
3418bfcc:	2300      	movs	r3, #0
3418bfce:	9703      	str	r7, [sp, #12]
3418bfd0:	f04f 0801 	mov.w	r8, #1
3418bfd4:	4f6b      	ldr	r7, [pc, #428]	@ (3418c184 <_vfiprintf_r+0x214>)
3418bfd6:	9309      	str	r3, [sp, #36]	@ 0x24
3418bfd8:	2320      	movs	r3, #32
3418bfda:	f88d 3029 	strb.w	r3, [sp, #41]	@ 0x29
3418bfde:	2330      	movs	r3, #48	@ 0x30
3418bfe0:	f88d 302a 	strb.w	r3, [sp, #42]	@ 0x2a
3418bfe4:	4623      	mov	r3, r4
3418bfe6:	4699      	mov	r9, r3
3418bfe8:	f813 2b01 	ldrb.w	r2, [r3], #1
3418bfec:	b10a      	cbz	r2, 3418bff2 <_vfiprintf_r+0x82>
3418bfee:	2a25      	cmp	r2, #37	@ 0x25
3418bff0:	d1f9      	bne.n	3418bfe6 <_vfiprintf_r+0x76>
3418bff2:	ebb9 0a04 	subs.w	sl, r9, r4
3418bff6:	d00b      	beq.n	3418c010 <_vfiprintf_r+0xa0>
3418bff8:	4653      	mov	r3, sl
3418bffa:	4622      	mov	r2, r4
3418bffc:	4629      	mov	r1, r5
3418bffe:	4630      	mov	r0, r6
3418c000:	f7ff ffa3 	bl	3418bf4a <__sfputs_r>
3418c004:	3001      	adds	r0, #1
3418c006:	f000 80a4 	beq.w	3418c152 <_vfiprintf_r+0x1e2>
3418c00a:	9a09      	ldr	r2, [sp, #36]	@ 0x24
3418c00c:	4452      	add	r2, sl
3418c00e:	9209      	str	r2, [sp, #36]	@ 0x24
3418c010:	f899 3000 	ldrb.w	r3, [r9]
3418c014:	2b00      	cmp	r3, #0
3418c016:	f000 809c 	beq.w	3418c152 <_vfiprintf_r+0x1e2>
3418c01a:	2300      	movs	r3, #0
3418c01c:	f04f 32ff 	mov.w	r2, #4294967295	@ 0xffffffff
3418c020:	f109 0901 	add.w	r9, r9, #1
3418c024:	9304      	str	r3, [sp, #16]
3418c026:	9307      	str	r3, [sp, #28]
3418c028:	f88d 3053 	strb.w	r3, [sp, #83]	@ 0x53
3418c02c:	931a      	str	r3, [sp, #104]	@ 0x68
3418c02e:	e9cd 2305 	strd	r2, r3, [sp, #20]
3418c032:	464c      	mov	r4, r9
3418c034:	2205      	movs	r2, #5
3418c036:	4853      	ldr	r0, [pc, #332]	@ (3418c184 <_vfiprintf_r+0x214>)
3418c038:	f814 1b01 	ldrb.w	r1, [r4], #1
3418c03c:	f7fe fcef 	bl	3418aa1e <memchr>
3418c040:	9b04      	ldr	r3, [sp, #16]
3418c042:	b9d0      	cbnz	r0, 3418c07a <_vfiprintf_r+0x10a>
3418c044:	06d9      	lsls	r1, r3, #27
3418c046:	bf44      	itt	mi
3418c048:	2220      	movmi	r2, #32
3418c04a:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418c04e:	071a      	lsls	r2, r3, #28
3418c050:	bf44      	itt	mi
3418c052:	222b      	movmi	r2, #43	@ 0x2b
3418c054:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418c058:	f899 2000 	ldrb.w	r2, [r9]
3418c05c:	2a2a      	cmp	r2, #42	@ 0x2a
3418c05e:	d013      	beq.n	3418c088 <_vfiprintf_r+0x118>
3418c060:	9a07      	ldr	r2, [sp, #28]
3418c062:	464c      	mov	r4, r9
3418c064:	2000      	movs	r0, #0
3418c066:	f04f 0c0a 	mov.w	ip, #10
3418c06a:	4621      	mov	r1, r4
3418c06c:	f811 3b01 	ldrb.w	r3, [r1], #1
3418c070:	3b30      	subs	r3, #48	@ 0x30
3418c072:	2b09      	cmp	r3, #9
3418c074:	d949      	bls.n	3418c10a <_vfiprintf_r+0x19a>
3418c076:	b968      	cbnz	r0, 3418c094 <_vfiprintf_r+0x124>
3418c078:	e013      	b.n	3418c0a2 <_vfiprintf_r+0x132>
3418c07a:	1bc0      	subs	r0, r0, r7
3418c07c:	46a1      	mov	r9, r4
3418c07e:	fa08 f000 	lsl.w	r0, r8, r0
3418c082:	4318      	orrs	r0, r3
3418c084:	9004      	str	r0, [sp, #16]
3418c086:	e7d4      	b.n	3418c032 <_vfiprintf_r+0xc2>
3418c088:	9a03      	ldr	r2, [sp, #12]
3418c08a:	1d11      	adds	r1, r2, #4
3418c08c:	6812      	ldr	r2, [r2, #0]
3418c08e:	2a00      	cmp	r2, #0
3418c090:	9103      	str	r1, [sp, #12]
3418c092:	db01      	blt.n	3418c098 <_vfiprintf_r+0x128>
3418c094:	9207      	str	r2, [sp, #28]
3418c096:	e004      	b.n	3418c0a2 <_vfiprintf_r+0x132>
3418c098:	4252      	negs	r2, r2
3418c09a:	f043 0302 	orr.w	r3, r3, #2
3418c09e:	9207      	str	r2, [sp, #28]
3418c0a0:	9304      	str	r3, [sp, #16]
3418c0a2:	7823      	ldrb	r3, [r4, #0]
3418c0a4:	2b2e      	cmp	r3, #46	@ 0x2e
3418c0a6:	d10a      	bne.n	3418c0be <_vfiprintf_r+0x14e>
3418c0a8:	7863      	ldrb	r3, [r4, #1]
3418c0aa:	2b2a      	cmp	r3, #42	@ 0x2a
3418c0ac:	d132      	bne.n	3418c114 <_vfiprintf_r+0x1a4>
3418c0ae:	9b03      	ldr	r3, [sp, #12]
3418c0b0:	3402      	adds	r4, #2
3418c0b2:	1d1a      	adds	r2, r3, #4
3418c0b4:	681b      	ldr	r3, [r3, #0]
3418c0b6:	ea43 73e3 	orr.w	r3, r3, r3, asr #31
3418c0ba:	9203      	str	r2, [sp, #12]
3418c0bc:	9305      	str	r3, [sp, #20]
3418c0be:	f8df 90d4 	ldr.w	r9, [pc, #212]	@ 3418c194 <_vfiprintf_r+0x224>
3418c0c2:	2203      	movs	r2, #3
3418c0c4:	7821      	ldrb	r1, [r4, #0]
3418c0c6:	4648      	mov	r0, r9
3418c0c8:	f7fe fca9 	bl	3418aa1e <memchr>
3418c0cc:	b138      	cbz	r0, 3418c0de <_vfiprintf_r+0x16e>
3418c0ce:	eba0 0009 	sub.w	r0, r0, r9
3418c0d2:	2240      	movs	r2, #64	@ 0x40
3418c0d4:	9b04      	ldr	r3, [sp, #16]
3418c0d6:	3401      	adds	r4, #1
3418c0d8:	4082      	lsls	r2, r0
3418c0da:	4313      	orrs	r3, r2
3418c0dc:	9304      	str	r3, [sp, #16]
3418c0de:	f814 1b01 	ldrb.w	r1, [r4], #1
3418c0e2:	2206      	movs	r2, #6
3418c0e4:	4828      	ldr	r0, [pc, #160]	@ (3418c188 <_vfiprintf_r+0x218>)
3418c0e6:	f88d 1028 	strb.w	r1, [sp, #40]	@ 0x28
3418c0ea:	f7fe fc98 	bl	3418aa1e <memchr>
3418c0ee:	2800      	cmp	r0, #0
3418c0f0:	d03e      	beq.n	3418c170 <_vfiprintf_r+0x200>
3418c0f2:	4826      	ldr	r0, [pc, #152]	@ (3418c18c <_vfiprintf_r+0x21c>)
3418c0f4:	bb18      	cbnz	r0, 3418c13e <_vfiprintf_r+0x1ce>
3418c0f6:	9b03      	ldr	r3, [sp, #12]
3418c0f8:	3307      	adds	r3, #7
3418c0fa:	f023 0307 	bic.w	r3, r3, #7
3418c0fe:	3308      	adds	r3, #8
3418c100:	9303      	str	r3, [sp, #12]
3418c102:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418c104:	4403      	add	r3, r0
3418c106:	9309      	str	r3, [sp, #36]	@ 0x24
3418c108:	e76c      	b.n	3418bfe4 <_vfiprintf_r+0x74>
3418c10a:	fb0c 3202 	mla	r2, ip, r2, r3
3418c10e:	460c      	mov	r4, r1
3418c110:	2001      	movs	r0, #1
3418c112:	e7aa      	b.n	3418c06a <_vfiprintf_r+0xfa>
3418c114:	2300      	movs	r3, #0
3418c116:	3401      	adds	r4, #1
3418c118:	f04f 0c0a 	mov.w	ip, #10
3418c11c:	4619      	mov	r1, r3
3418c11e:	9305      	str	r3, [sp, #20]
3418c120:	4620      	mov	r0, r4
3418c122:	f810 2b01 	ldrb.w	r2, [r0], #1
3418c126:	3a30      	subs	r2, #48	@ 0x30
3418c128:	2a09      	cmp	r2, #9
3418c12a:	d903      	bls.n	3418c134 <_vfiprintf_r+0x1c4>
3418c12c:	2b00      	cmp	r3, #0
3418c12e:	d0c6      	beq.n	3418c0be <_vfiprintf_r+0x14e>
3418c130:	9105      	str	r1, [sp, #20]
3418c132:	e7c4      	b.n	3418c0be <_vfiprintf_r+0x14e>
3418c134:	fb0c 2101 	mla	r1, ip, r1, r2
3418c138:	4604      	mov	r4, r0
3418c13a:	2301      	movs	r3, #1
3418c13c:	e7f0      	b.n	3418c120 <_vfiprintf_r+0x1b0>
3418c13e:	ab03      	add	r3, sp, #12
3418c140:	462a      	mov	r2, r5
3418c142:	a904      	add	r1, sp, #16
3418c144:	4630      	mov	r0, r6
3418c146:	9300      	str	r3, [sp, #0]
3418c148:	4b11      	ldr	r3, [pc, #68]	@ (3418c190 <_vfiprintf_r+0x220>)
3418c14a:	f7fd fe2d 	bl	34189da8 <_printf_float>
3418c14e:	1c43      	adds	r3, r0, #1
3418c150:	d1d7      	bne.n	3418c102 <_vfiprintf_r+0x192>
3418c152:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418c154:	07d9      	lsls	r1, r3, #31
3418c156:	d405      	bmi.n	3418c164 <_vfiprintf_r+0x1f4>
3418c158:	89ab      	ldrh	r3, [r5, #12]
3418c15a:	059a      	lsls	r2, r3, #22
3418c15c:	d402      	bmi.n	3418c164 <_vfiprintf_r+0x1f4>
3418c15e:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418c160:	f7fe fc5c 	bl	3418aa1c <__retarget_lock_release_recursive>
3418c164:	89ab      	ldrh	r3, [r5, #12]
3418c166:	065b      	lsls	r3, r3, #25
3418c168:	f53f af24 	bmi.w	3418bfb4 <_vfiprintf_r+0x44>
3418c16c:	9809      	ldr	r0, [sp, #36]	@ 0x24
3418c16e:	e723      	b.n	3418bfb8 <_vfiprintf_r+0x48>
3418c170:	ab03      	add	r3, sp, #12
3418c172:	462a      	mov	r2, r5
3418c174:	a904      	add	r1, sp, #16
3418c176:	4630      	mov	r0, r6
3418c178:	9300      	str	r3, [sp, #0]
3418c17a:	4b05      	ldr	r3, [pc, #20]	@ (3418c190 <_vfiprintf_r+0x220>)
3418c17c:	f7fe f8a0 	bl	3418a2c0 <_printf_i>
3418c180:	e7e5      	b.n	3418c14e <_vfiprintf_r+0x1de>
3418c182:	bf00      	nop
3418c184:	3418f09a 	.word	0x3418f09a
3418c188:	3418f0a4 	.word	0x3418f0a4
3418c18c:	34189da9 	.word	0x34189da9
3418c190:	3418bf4b 	.word	0x3418bf4b
3418c194:	3418f0a0 	.word	0x3418f0a0

3418c198 <__sflush_r>:
3418c198:	f9b1 200c 	ldrsh.w	r2, [r1, #12]
3418c19c:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418c1a0:	0716      	lsls	r6, r2, #28
3418c1a2:	4605      	mov	r5, r0
3418c1a4:	460c      	mov	r4, r1
3418c1a6:	d451      	bmi.n	3418c24c <__sflush_r+0xb4>
3418c1a8:	684b      	ldr	r3, [r1, #4]
3418c1aa:	2b00      	cmp	r3, #0
3418c1ac:	dc02      	bgt.n	3418c1b4 <__sflush_r+0x1c>
3418c1ae:	6c0b      	ldr	r3, [r1, #64]	@ 0x40
3418c1b0:	2b00      	cmp	r3, #0
3418c1b2:	dd49      	ble.n	3418c248 <__sflush_r+0xb0>
3418c1b4:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418c1b6:	2e00      	cmp	r6, #0
3418c1b8:	d046      	beq.n	3418c248 <__sflush_r+0xb0>
3418c1ba:	2300      	movs	r3, #0
3418c1bc:	f412 5280 	ands.w	r2, r2, #4096	@ 0x1000
3418c1c0:	682f      	ldr	r7, [r5, #0]
3418c1c2:	602b      	str	r3, [r5, #0]
3418c1c4:	d031      	beq.n	3418c22a <__sflush_r+0x92>
3418c1c6:	6d62      	ldr	r2, [r4, #84]	@ 0x54
3418c1c8:	89a3      	ldrh	r3, [r4, #12]
3418c1ca:	0759      	lsls	r1, r3, #29
3418c1cc:	d505      	bpl.n	3418c1da <__sflush_r+0x42>
3418c1ce:	6863      	ldr	r3, [r4, #4]
3418c1d0:	1ad2      	subs	r2, r2, r3
3418c1d2:	6b63      	ldr	r3, [r4, #52]	@ 0x34
3418c1d4:	b10b      	cbz	r3, 3418c1da <__sflush_r+0x42>
3418c1d6:	6c23      	ldr	r3, [r4, #64]	@ 0x40
3418c1d8:	1ad2      	subs	r2, r2, r3
3418c1da:	2300      	movs	r3, #0
3418c1dc:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418c1de:	6a21      	ldr	r1, [r4, #32]
3418c1e0:	4628      	mov	r0, r5
3418c1e2:	47b0      	blx	r6
3418c1e4:	1c42      	adds	r2, r0, #1
3418c1e6:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418c1ea:	d106      	bne.n	3418c1fa <__sflush_r+0x62>
3418c1ec:	6829      	ldr	r1, [r5, #0]
3418c1ee:	291d      	cmp	r1, #29
3418c1f0:	d845      	bhi.n	3418c27e <__sflush_r+0xe6>
3418c1f2:	4a28      	ldr	r2, [pc, #160]	@ (3418c294 <__sflush_r+0xfc>)
3418c1f4:	40ca      	lsrs	r2, r1
3418c1f6:	07d6      	lsls	r6, r2, #31
3418c1f8:	d541      	bpl.n	3418c27e <__sflush_r+0xe6>
3418c1fa:	2200      	movs	r2, #0
3418c1fc:	04d9      	lsls	r1, r3, #19
3418c1fe:	6062      	str	r2, [r4, #4]
3418c200:	6922      	ldr	r2, [r4, #16]
3418c202:	6022      	str	r2, [r4, #0]
3418c204:	d504      	bpl.n	3418c210 <__sflush_r+0x78>
3418c206:	1c42      	adds	r2, r0, #1
3418c208:	d101      	bne.n	3418c20e <__sflush_r+0x76>
3418c20a:	682b      	ldr	r3, [r5, #0]
3418c20c:	b903      	cbnz	r3, 3418c210 <__sflush_r+0x78>
3418c20e:	6560      	str	r0, [r4, #84]	@ 0x54
3418c210:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418c212:	602f      	str	r7, [r5, #0]
3418c214:	b1c1      	cbz	r1, 3418c248 <__sflush_r+0xb0>
3418c216:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418c21a:	4299      	cmp	r1, r3
3418c21c:	d002      	beq.n	3418c224 <__sflush_r+0x8c>
3418c21e:	4628      	mov	r0, r5
3418c220:	f7ff f9f0 	bl	3418b604 <_free_r>
3418c224:	2300      	movs	r3, #0
3418c226:	6363      	str	r3, [r4, #52]	@ 0x34
3418c228:	e00e      	b.n	3418c248 <__sflush_r+0xb0>
3418c22a:	2301      	movs	r3, #1
3418c22c:	6a21      	ldr	r1, [r4, #32]
3418c22e:	4628      	mov	r0, r5
3418c230:	47b0      	blx	r6
3418c232:	4602      	mov	r2, r0
3418c234:	1c50      	adds	r0, r2, #1
3418c236:	d1c7      	bne.n	3418c1c8 <__sflush_r+0x30>
3418c238:	682b      	ldr	r3, [r5, #0]
3418c23a:	2b00      	cmp	r3, #0
3418c23c:	d0c4      	beq.n	3418c1c8 <__sflush_r+0x30>
3418c23e:	2b1d      	cmp	r3, #29
3418c240:	d001      	beq.n	3418c246 <__sflush_r+0xae>
3418c242:	2b16      	cmp	r3, #22
3418c244:	d119      	bne.n	3418c27a <__sflush_r+0xe2>
3418c246:	602f      	str	r7, [r5, #0]
3418c248:	2000      	movs	r0, #0
3418c24a:	e01d      	b.n	3418c288 <__sflush_r+0xf0>
3418c24c:	690f      	ldr	r7, [r1, #16]
3418c24e:	2f00      	cmp	r7, #0
3418c250:	d0fa      	beq.n	3418c248 <__sflush_r+0xb0>
3418c252:	0793      	lsls	r3, r2, #30
3418c254:	680e      	ldr	r6, [r1, #0]
3418c256:	600f      	str	r7, [r1, #0]
3418c258:	bf0c      	ite	eq
3418c25a:	694b      	ldreq	r3, [r1, #20]
3418c25c:	2300      	movne	r3, #0
3418c25e:	eba6 0807 	sub.w	r8, r6, r7
3418c262:	608b      	str	r3, [r1, #8]
3418c264:	f1b8 0f00 	cmp.w	r8, #0
3418c268:	ddee      	ble.n	3418c248 <__sflush_r+0xb0>
3418c26a:	4643      	mov	r3, r8
3418c26c:	463a      	mov	r2, r7
3418c26e:	6a21      	ldr	r1, [r4, #32]
3418c270:	4628      	mov	r0, r5
3418c272:	6aa6      	ldr	r6, [r4, #40]	@ 0x28
3418c274:	47b0      	blx	r6
3418c276:	2800      	cmp	r0, #0
3418c278:	dc08      	bgt.n	3418c28c <__sflush_r+0xf4>
3418c27a:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418c27e:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418c282:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418c286:	81a3      	strh	r3, [r4, #12]
3418c288:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418c28c:	4407      	add	r7, r0
3418c28e:	eba8 0800 	sub.w	r8, r8, r0
3418c292:	e7e7      	b.n	3418c264 <__sflush_r+0xcc>
3418c294:	20400001 	.word	0x20400001

3418c298 <_fflush_r>:
3418c298:	b538      	push	{r3, r4, r5, lr}
3418c29a:	690b      	ldr	r3, [r1, #16]
3418c29c:	4605      	mov	r5, r0
3418c29e:	460c      	mov	r4, r1
3418c2a0:	b913      	cbnz	r3, 3418c2a8 <_fflush_r+0x10>
3418c2a2:	2500      	movs	r5, #0
3418c2a4:	4628      	mov	r0, r5
3418c2a6:	bd38      	pop	{r3, r4, r5, pc}
3418c2a8:	b118      	cbz	r0, 3418c2b2 <_fflush_r+0x1a>
3418c2aa:	6a03      	ldr	r3, [r0, #32]
3418c2ac:	b90b      	cbnz	r3, 3418c2b2 <_fflush_r+0x1a>
3418c2ae:	f7fe f9bb 	bl	3418a628 <__sinit>
3418c2b2:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418c2b6:	2b00      	cmp	r3, #0
3418c2b8:	d0f3      	beq.n	3418c2a2 <_fflush_r+0xa>
3418c2ba:	6e62      	ldr	r2, [r4, #100]	@ 0x64
3418c2bc:	07d0      	lsls	r0, r2, #31
3418c2be:	d404      	bmi.n	3418c2ca <_fflush_r+0x32>
3418c2c0:	0599      	lsls	r1, r3, #22
3418c2c2:	d402      	bmi.n	3418c2ca <_fflush_r+0x32>
3418c2c4:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418c2c6:	f7fe fba8 	bl	3418aa1a <__retarget_lock_acquire_recursive>
3418c2ca:	4628      	mov	r0, r5
3418c2cc:	4621      	mov	r1, r4
3418c2ce:	f7ff ff63 	bl	3418c198 <__sflush_r>
3418c2d2:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418c2d4:	4605      	mov	r5, r0
3418c2d6:	07da      	lsls	r2, r3, #31
3418c2d8:	d4e4      	bmi.n	3418c2a4 <_fflush_r+0xc>
3418c2da:	89a3      	ldrh	r3, [r4, #12]
3418c2dc:	059b      	lsls	r3, r3, #22
3418c2de:	d4e1      	bmi.n	3418c2a4 <_fflush_r+0xc>
3418c2e0:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418c2e2:	f7fe fb9b 	bl	3418aa1c <__retarget_lock_release_recursive>
3418c2e6:	e7dd      	b.n	3418c2a4 <_fflush_r+0xc>

3418c2e8 <__swhatbuf_r>:
3418c2e8:	b570      	push	{r4, r5, r6, lr}
3418c2ea:	460c      	mov	r4, r1
3418c2ec:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418c2f0:	b096      	sub	sp, #88	@ 0x58
3418c2f2:	4615      	mov	r5, r2
3418c2f4:	2900      	cmp	r1, #0
3418c2f6:	461e      	mov	r6, r3
3418c2f8:	da0a      	bge.n	3418c310 <__swhatbuf_r+0x28>
3418c2fa:	89a1      	ldrh	r1, [r4, #12]
3418c2fc:	f011 0180 	ands.w	r1, r1, #128	@ 0x80
3418c300:	d113      	bne.n	3418c32a <__swhatbuf_r+0x42>
3418c302:	f44f 6280 	mov.w	r2, #1024	@ 0x400
3418c306:	2000      	movs	r0, #0
3418c308:	6031      	str	r1, [r6, #0]
3418c30a:	602a      	str	r2, [r5, #0]
3418c30c:	b016      	add	sp, #88	@ 0x58
3418c30e:	bd70      	pop	{r4, r5, r6, pc}
3418c310:	466a      	mov	r2, sp
3418c312:	f000 f847 	bl	3418c3a4 <_fstat_r>
3418c316:	2800      	cmp	r0, #0
3418c318:	dbef      	blt.n	3418c2fa <__swhatbuf_r+0x12>
3418c31a:	9901      	ldr	r1, [sp, #4]
3418c31c:	f401 4170 	and.w	r1, r1, #61440	@ 0xf000
3418c320:	f5a1 5300 	sub.w	r3, r1, #8192	@ 0x2000
3418c324:	4259      	negs	r1, r3
3418c326:	4159      	adcs	r1, r3
3418c328:	e7eb      	b.n	3418c302 <__swhatbuf_r+0x1a>
3418c32a:	2100      	movs	r1, #0
3418c32c:	2240      	movs	r2, #64	@ 0x40
3418c32e:	e7ea      	b.n	3418c306 <__swhatbuf_r+0x1e>

3418c330 <__smakebuf_r>:
3418c330:	898b      	ldrh	r3, [r1, #12]
3418c332:	b573      	push	{r0, r1, r4, r5, r6, lr}
3418c334:	079e      	lsls	r6, r3, #30
3418c336:	4605      	mov	r5, r0
3418c338:	460c      	mov	r4, r1
3418c33a:	d507      	bpl.n	3418c34c <__smakebuf_r+0x1c>
3418c33c:	f104 0347 	add.w	r3, r4, #71	@ 0x47
3418c340:	6023      	str	r3, [r4, #0]
3418c342:	6123      	str	r3, [r4, #16]
3418c344:	2301      	movs	r3, #1
3418c346:	6163      	str	r3, [r4, #20]
3418c348:	b002      	add	sp, #8
3418c34a:	bd70      	pop	{r4, r5, r6, pc}
3418c34c:	ab01      	add	r3, sp, #4
3418c34e:	466a      	mov	r2, sp
3418c350:	f7ff ffca 	bl	3418c2e8 <__swhatbuf_r>
3418c354:	9e00      	ldr	r6, [sp, #0]
3418c356:	4628      	mov	r0, r5
3418c358:	4631      	mov	r1, r6
3418c35a:	f7ff f9c7 	bl	3418b6ec <_malloc_r>
3418c35e:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418c362:	b938      	cbnz	r0, 3418c374 <__smakebuf_r+0x44>
3418c364:	059a      	lsls	r2, r3, #22
3418c366:	d4ef      	bmi.n	3418c348 <__smakebuf_r+0x18>
3418c368:	f023 0303 	bic.w	r3, r3, #3
3418c36c:	f043 0302 	orr.w	r3, r3, #2
3418c370:	81a3      	strh	r3, [r4, #12]
3418c372:	e7e3      	b.n	3418c33c <__smakebuf_r+0xc>
3418c374:	f043 0380 	orr.w	r3, r3, #128	@ 0x80
3418c378:	6020      	str	r0, [r4, #0]
3418c37a:	81a3      	strh	r3, [r4, #12]
3418c37c:	9b01      	ldr	r3, [sp, #4]
3418c37e:	e9c4 0604 	strd	r0, r6, [r4, #16]
3418c382:	2b00      	cmp	r3, #0
3418c384:	d0e0      	beq.n	3418c348 <__smakebuf_r+0x18>
3418c386:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418c38a:	4628      	mov	r0, r5
3418c38c:	f000 f81c 	bl	3418c3c8 <_isatty_r>
3418c390:	2800      	cmp	r0, #0
3418c392:	d0d9      	beq.n	3418c348 <__smakebuf_r+0x18>
3418c394:	89a3      	ldrh	r3, [r4, #12]
3418c396:	f023 0303 	bic.w	r3, r3, #3
3418c39a:	f043 0301 	orr.w	r3, r3, #1
3418c39e:	81a3      	strh	r3, [r4, #12]
3418c3a0:	e7d2      	b.n	3418c348 <__smakebuf_r+0x18>
	...

3418c3a4 <_fstat_r>:
3418c3a4:	b538      	push	{r3, r4, r5, lr}
3418c3a6:	2300      	movs	r3, #0
3418c3a8:	4d06      	ldr	r5, [pc, #24]	@ (3418c3c4 <_fstat_r+0x20>)
3418c3aa:	4604      	mov	r4, r0
3418c3ac:	4608      	mov	r0, r1
3418c3ae:	4611      	mov	r1, r2
3418c3b0:	602b      	str	r3, [r5, #0]
3418c3b2:	f7fc fac7 	bl	34188944 <_fstat>
3418c3b6:	1c43      	adds	r3, r0, #1
3418c3b8:	d102      	bne.n	3418c3c0 <_fstat_r+0x1c>
3418c3ba:	682b      	ldr	r3, [r5, #0]
3418c3bc:	b103      	cbz	r3, 3418c3c0 <_fstat_r+0x1c>
3418c3be:	6023      	str	r3, [r4, #0]
3418c3c0:	bd38      	pop	{r3, r4, r5, pc}
3418c3c2:	bf00      	nop
3418c3c4:	341ca834 	.word	0x341ca834

3418c3c8 <_isatty_r>:
3418c3c8:	b538      	push	{r3, r4, r5, lr}
3418c3ca:	2300      	movs	r3, #0
3418c3cc:	4d05      	ldr	r5, [pc, #20]	@ (3418c3e4 <_isatty_r+0x1c>)
3418c3ce:	4604      	mov	r4, r0
3418c3d0:	4608      	mov	r0, r1
3418c3d2:	602b      	str	r3, [r5, #0]
3418c3d4:	f7fc fabc 	bl	34188950 <_isatty>
3418c3d8:	1c43      	adds	r3, r0, #1
3418c3da:	d102      	bne.n	3418c3e2 <_isatty_r+0x1a>
3418c3dc:	682b      	ldr	r3, [r5, #0]
3418c3de:	b103      	cbz	r3, 3418c3e2 <_isatty_r+0x1a>
3418c3e0:	6023      	str	r3, [r4, #0]
3418c3e2:	bd38      	pop	{r3, r4, r5, pc}
3418c3e4:	341ca834 	.word	0x341ca834

3418c3e8 <_sbrk_r>:
3418c3e8:	b538      	push	{r3, r4, r5, lr}
3418c3ea:	2300      	movs	r3, #0
3418c3ec:	4d05      	ldr	r5, [pc, #20]	@ (3418c404 <_sbrk_r+0x1c>)
3418c3ee:	4604      	mov	r4, r0
3418c3f0:	4608      	mov	r0, r1
3418c3f2:	602b      	str	r3, [r5, #0]
3418c3f4:	f7fc fab0 	bl	34188958 <_sbrk>
3418c3f8:	1c43      	adds	r3, r0, #1
3418c3fa:	d102      	bne.n	3418c402 <_sbrk_r+0x1a>
3418c3fc:	682b      	ldr	r3, [r5, #0]
3418c3fe:	b103      	cbz	r3, 3418c402 <_sbrk_r+0x1a>
3418c400:	6023      	str	r3, [r4, #0]
3418c402:	bd38      	pop	{r3, r4, r5, pc}
3418c404:	341ca834 	.word	0x341ca834

3418c408 <__assert_func>:
3418c408:	b51f      	push	{r0, r1, r2, r3, r4, lr}
3418c40a:	4614      	mov	r4, r2
3418c40c:	461a      	mov	r2, r3
3418c40e:	4b09      	ldr	r3, [pc, #36]	@ (3418c434 <__assert_func+0x2c>)
3418c410:	4605      	mov	r5, r0
3418c412:	681b      	ldr	r3, [r3, #0]
3418c414:	68d8      	ldr	r0, [r3, #12]
3418c416:	b14c      	cbz	r4, 3418c42c <__assert_func+0x24>
3418c418:	4b07      	ldr	r3, [pc, #28]	@ (3418c438 <__assert_func+0x30>)
3418c41a:	9100      	str	r1, [sp, #0]
3418c41c:	4907      	ldr	r1, [pc, #28]	@ (3418c43c <__assert_func+0x34>)
3418c41e:	e9cd 3401 	strd	r3, r4, [sp, #4]
3418c422:	462b      	mov	r3, r5
3418c424:	f000 f842 	bl	3418c4ac <fiprintf>
3418c428:	f000 f852 	bl	3418c4d0 <abort>
3418c42c:	4b04      	ldr	r3, [pc, #16]	@ (3418c440 <__assert_func+0x38>)
3418c42e:	461c      	mov	r4, r3
3418c430:	e7f3      	b.n	3418c41a <__assert_func+0x12>
3418c432:	bf00      	nop
3418c434:	341c3820 	.word	0x341c3820
3418c438:	3418f0b5 	.word	0x3418f0b5
3418c43c:	3418f0c2 	.word	0x3418f0c2
3418c440:	3418f0f0 	.word	0x3418f0f0

3418c444 <_calloc_r>:
3418c444:	b570      	push	{r4, r5, r6, lr}
3418c446:	fba1 5402 	umull	r5, r4, r1, r2
3418c44a:	b934      	cbnz	r4, 3418c45a <_calloc_r+0x16>
3418c44c:	4629      	mov	r1, r5
3418c44e:	f7ff f94d 	bl	3418b6ec <_malloc_r>
3418c452:	4606      	mov	r6, r0
3418c454:	b928      	cbnz	r0, 3418c462 <_calloc_r+0x1e>
3418c456:	4630      	mov	r0, r6
3418c458:	bd70      	pop	{r4, r5, r6, pc}
3418c45a:	220c      	movs	r2, #12
3418c45c:	2600      	movs	r6, #0
3418c45e:	6002      	str	r2, [r0, #0]
3418c460:	e7f9      	b.n	3418c456 <_calloc_r+0x12>
3418c462:	462a      	mov	r2, r5
3418c464:	4621      	mov	r1, r4
3418c466:	f7fe fa5b 	bl	3418a920 <memset>
3418c46a:	e7f4      	b.n	3418c456 <_calloc_r+0x12>

3418c46c <__ascii_mbtowc>:
3418c46c:	b082      	sub	sp, #8
3418c46e:	b901      	cbnz	r1, 3418c472 <__ascii_mbtowc+0x6>
3418c470:	a901      	add	r1, sp, #4
3418c472:	b142      	cbz	r2, 3418c486 <__ascii_mbtowc+0x1a>
3418c474:	b14b      	cbz	r3, 3418c48a <__ascii_mbtowc+0x1e>
3418c476:	7813      	ldrb	r3, [r2, #0]
3418c478:	600b      	str	r3, [r1, #0]
3418c47a:	7812      	ldrb	r2, [r2, #0]
3418c47c:	1e10      	subs	r0, r2, #0
3418c47e:	bf18      	it	ne
3418c480:	2001      	movne	r0, #1
3418c482:	b002      	add	sp, #8
3418c484:	4770      	bx	lr
3418c486:	4610      	mov	r0, r2
3418c488:	e7fb      	b.n	3418c482 <__ascii_mbtowc+0x16>
3418c48a:	f06f 0001 	mvn.w	r0, #1
3418c48e:	e7f8      	b.n	3418c482 <__ascii_mbtowc+0x16>

3418c490 <__ascii_wctomb>:
3418c490:	4603      	mov	r3, r0
3418c492:	4608      	mov	r0, r1
3418c494:	b141      	cbz	r1, 3418c4a8 <__ascii_wctomb+0x18>
3418c496:	2aff      	cmp	r2, #255	@ 0xff
3418c498:	d904      	bls.n	3418c4a4 <__ascii_wctomb+0x14>
3418c49a:	228a      	movs	r2, #138	@ 0x8a
3418c49c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418c4a0:	601a      	str	r2, [r3, #0]
3418c4a2:	4770      	bx	lr
3418c4a4:	2001      	movs	r0, #1
3418c4a6:	700a      	strb	r2, [r1, #0]
3418c4a8:	4770      	bx	lr
	...

3418c4ac <fiprintf>:
3418c4ac:	b40e      	push	{r1, r2, r3}
3418c4ae:	b503      	push	{r0, r1, lr}
3418c4b0:	ab03      	add	r3, sp, #12
3418c4b2:	4601      	mov	r1, r0
3418c4b4:	4805      	ldr	r0, [pc, #20]	@ (3418c4cc <fiprintf+0x20>)
3418c4b6:	f853 2b04 	ldr.w	r2, [r3], #4
3418c4ba:	6800      	ldr	r0, [r0, #0]
3418c4bc:	9301      	str	r3, [sp, #4]
3418c4be:	f7ff fd57 	bl	3418bf70 <_vfiprintf_r>
3418c4c2:	b002      	add	sp, #8
3418c4c4:	f85d eb04 	ldr.w	lr, [sp], #4
3418c4c8:	b003      	add	sp, #12
3418c4ca:	4770      	bx	lr
3418c4cc:	341c3820 	.word	0x341c3820

3418c4d0 <abort>:
3418c4d0:	2006      	movs	r0, #6
3418c4d2:	b508      	push	{r3, lr}
3418c4d4:	f000 f82c 	bl	3418c530 <raise>
3418c4d8:	2001      	movs	r0, #1
3418c4da:	f7fc fa0d 	bl	341888f8 <_exit>

3418c4de <_raise_r>:
3418c4de:	291f      	cmp	r1, #31
3418c4e0:	b538      	push	{r3, r4, r5, lr}
3418c4e2:	4605      	mov	r5, r0
3418c4e4:	460c      	mov	r4, r1
3418c4e6:	d904      	bls.n	3418c4f2 <_raise_r+0x14>
3418c4e8:	2316      	movs	r3, #22
3418c4ea:	6003      	str	r3, [r0, #0]
3418c4ec:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418c4f0:	bd38      	pop	{r3, r4, r5, pc}
3418c4f2:	6bc2      	ldr	r2, [r0, #60]	@ 0x3c
3418c4f4:	b112      	cbz	r2, 3418c4fc <_raise_r+0x1e>
3418c4f6:	f852 3021 	ldr.w	r3, [r2, r1, lsl #2]
3418c4fa:	b94b      	cbnz	r3, 3418c510 <_raise_r+0x32>
3418c4fc:	4628      	mov	r0, r5
3418c4fe:	f000 f831 	bl	3418c564 <_getpid_r>
3418c502:	4622      	mov	r2, r4
3418c504:	4601      	mov	r1, r0
3418c506:	4628      	mov	r0, r5
3418c508:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418c50c:	f000 b818 	b.w	3418c540 <_kill_r>
3418c510:	2b01      	cmp	r3, #1
3418c512:	d00a      	beq.n	3418c52a <_raise_r+0x4c>
3418c514:	1c59      	adds	r1, r3, #1
3418c516:	d103      	bne.n	3418c520 <_raise_r+0x42>
3418c518:	2316      	movs	r3, #22
3418c51a:	6003      	str	r3, [r0, #0]
3418c51c:	2001      	movs	r0, #1
3418c51e:	e7e7      	b.n	3418c4f0 <_raise_r+0x12>
3418c520:	2100      	movs	r1, #0
3418c522:	4620      	mov	r0, r4
3418c524:	f842 1024 	str.w	r1, [r2, r4, lsl #2]
3418c528:	4798      	blx	r3
3418c52a:	2000      	movs	r0, #0
3418c52c:	e7e0      	b.n	3418c4f0 <_raise_r+0x12>
	...

3418c530 <raise>:
3418c530:	4b02      	ldr	r3, [pc, #8]	@ (3418c53c <raise+0xc>)
3418c532:	4601      	mov	r1, r0
3418c534:	6818      	ldr	r0, [r3, #0]
3418c536:	f7ff bfd2 	b.w	3418c4de <_raise_r>
3418c53a:	bf00      	nop
3418c53c:	341c3820 	.word	0x341c3820

3418c540 <_kill_r>:
3418c540:	b538      	push	{r3, r4, r5, lr}
3418c542:	2300      	movs	r3, #0
3418c544:	4d06      	ldr	r5, [pc, #24]	@ (3418c560 <_kill_r+0x20>)
3418c546:	4604      	mov	r4, r0
3418c548:	4608      	mov	r0, r1
3418c54a:	4611      	mov	r1, r2
3418c54c:	602b      	str	r3, [r5, #0]
3418c54e:	f7fc f9c9 	bl	341888e4 <_kill>
3418c552:	1c43      	adds	r3, r0, #1
3418c554:	d102      	bne.n	3418c55c <_kill_r+0x1c>
3418c556:	682b      	ldr	r3, [r5, #0]
3418c558:	b103      	cbz	r3, 3418c55c <_kill_r+0x1c>
3418c55a:	6023      	str	r3, [r4, #0]
3418c55c:	bd38      	pop	{r3, r4, r5, pc}
3418c55e:	bf00      	nop
3418c560:	341ca834 	.word	0x341ca834

3418c564 <_getpid_r>:
3418c564:	f7fc b9bc 	b.w	341888e0 <_getpid>

3418c568 <_init>:
3418c568:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418c56a:	bf00      	nop
3418c56c:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418c56e:	bc08      	pop	{r3}
3418c570:	469e      	mov	lr, r3
3418c572:	4770      	bx	lr

3418c574 <_fini>:
3418c574:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418c576:	bf00      	nop
3418c578:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418c57a:	bc08      	pop	{r3}
3418c57c:	469e      	mov	lr, r3
3418c57e:	4770      	bx	lr

Disassembly of section .gnu.sgstubs:

34192ce0 <SECURE_SystemCoreClockUpdate>:
34192ce0:	e97f e97f 	sg
34192ce4:	f7f6 b808 	b.w	34188cf8 <__acle_se_SECURE_SystemCoreClockUpdate>
	...
