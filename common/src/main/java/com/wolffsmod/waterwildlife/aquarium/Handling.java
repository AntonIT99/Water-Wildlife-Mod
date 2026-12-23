package com.wolffsmod.waterwildlife.aquarium;

import com.wolffsmod.waterwildlife.WaterWildlife;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.network.chat.Component;
import net.minecraft.sounds.SoundEvent;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.sounds.SoundSource;
import net.minecraft.tags.TagKey;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.ItemUtils;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.SoundType;
import net.minecraft.world.level.block.state.BlockState;

/** What players can do with an aquarium of any size. */
abstract class Handling
{
    private static final String KEY = "message.waterwildlife.aquarium.";
    private static final TagKey<Block> GROUND = TagKey.create(Registries.BLOCK, WaterWildlife.id("aquarium/ground"));
    private static final TagKey<Block> DECORATION = TagKey.create(Registries.BLOCK, WaterWildlife.id("aquarium/decoration"));

    protected final BlockState state;
    protected final Level level;
    protected final BlockPos pos;
    protected final Player player;
    protected final InteractionHand hand;
    protected final ItemStack stack;

    protected Handling(BlockState state, Level level, BlockPos pos, Player player, InteractionHand hand)
    {
        this.state = state;
        this.level = level;
        this.pos = pos;
        this.player = player;
        this.hand = hand;
        this.stack = player.getItemInHand(hand);
    }

    /** The part of the bottom that the player means, or null. */
    @Nullable
    abstract FurnishedEntity bottom();

    protected InteractionResult done()
    {
        return InteractionResult.sidedSuccess(this.level.isClientSide());
    }

    protected void tell(String message)
    {
        if (!this.level.isClientSide())
            this.player.displayClientMessage(Component.translatable(KEY + message), true);
    }

    protected void sound(SoundEvent sound)
    {
        this.level.playSound(this.player, this.pos, sound, SoundSource.BLOCKS, 1.0F, 1.0F);
    }

    protected void soundForAll(SoundEvent sound)
    {
        this.level.playSound(null, this.pos, sound, SoundSource.BLOCKS, 1.0F, 1.0F);
    }

    protected boolean evaporates()
    {
        if (!this.level.dimensionType().ultraWarm())
            return false;
        sound(SoundEvents.FIRE_EXTINGUISH);
        return true;
    }

    /** One bucket in the hand becomes another. */
    protected void exchange(ItemStack bucket)
    {
        this.player.setItemInHand(this.hand, ItemUtils.createFilledResult(this.stack, this.player, bucket));
    }

    /** What the held block becomes in an aquarium, or null if it has no place there. */
    @Nullable
    protected BlockState content()
    {
        if (!(this.stack.getItem() instanceof BlockItem item))
            return null;
        BlockState content = item.getBlock().defaultBlockState();
        return content.is(GROUND) || content.is(DECORATION) ? content : null;
    }

    protected InteractionResult takeContent()
    {
        FurnishedEntity bottom = bottom();
        if (bottom == null || bottom.decoration().isAir() && bottom.ground().isAir())
            return InteractionResult.PASS;
        boolean isDecoration = !bottom.decoration().isAir();
        BlockState taken = isDecoration ? bottom.decoration() : bottom.ground();
        BlockState nothing = Blocks.AIR.defaultBlockState();
        if (!this.level.isClientSide())
        {
            if (isDecoration)
                bottom.setDecoration(nothing);
            else
                bottom.setGround(nothing);
            give(new ItemStack(taken.getBlock()));
            Aquariums.changed(this.level, this.pos);
        }
        sound(taken.getSoundType().getBreakSound());
        return done();
    }

    protected void give(ItemStack given)
    {
        if (!this.player.getAbilities().instabuild && !this.player.getInventory().add(given))
            this.player.drop(given, false);
    }

    protected InteractionResult withContent(BlockState content)
    {
        FurnishedEntity bottom = bottom();
        if (bottom == null)
            return InteractionResult.PASS;
        boolean isGround = content.is(GROUND);
        BlockState before = isGround ? bottom.ground() : bottom.decoration();
        if (before.is(content.getBlock()))
            return InteractionResult.CONSUME;
        if (!this.level.isClientSide())
        {
            if (isGround)
                bottom.setGround(content);
            else
                bottom.setDecoration(content);
            useUpOne();
            if (!before.isAir())
                give(new ItemStack(before.getBlock()));
            Aquariums.changed(this.level, this.pos);
        }
        SoundType sound = content.getSoundType();
        sound(sound.getPlaceSound());
        return done();
    }

    protected void useUpOne()
    {
        if (!this.player.getAbilities().instabuild)
            this.stack.shrink(1);
    }
}
