package com.wolffsmod.waterwildlife.platform;

import net.minecraft.core.BlockPos;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.BlockGetter;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.BaseEntityBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.level.material.Fluids;
import net.minecraft.world.level.pathfinder.PathComputationType;
import net.minecraft.world.phys.BlockHitResult;

/** A block that remembers something and that players use with their hands. The versions ask for both in different ways. */
public abstract class HandledBlock extends BaseEntityBlock
{
    protected HandledBlock(Properties properties)
    {
        super(properties);
    }

    /** A right click, whatever is in that hand. {@link InteractionResult#PASS} leaves it to the item. */
    protected abstract InteractionResult touch(BlockState state, Level level, BlockPos pos, Player player, InteractionHand hand, BlockHitResult hit);

    /** Whether an animal that moves in this way may plan its path through it. */
    protected abstract boolean isPassable(BlockState state, PathComputationType type);

    @SuppressWarnings("deprecation")
    @Override
    public final InteractionResult use(BlockState state, Level level, BlockPos pos, Player player, InteractionHand hand, BlockHitResult hit)
    {
        return touch(state, level, pos, player, hand, hit);
    }

    @SuppressWarnings("deprecation")
    @Override
    public final boolean isPathfindable(BlockState state, BlockGetter level, BlockPos pos, PathComputationType type)
    {
        return isPassable(state, type);
    }

    /** Vanilla leaves the water of a block behind when it is broken. This one takes it along. */
    @Override
    public boolean onDestroyedByPlayer(BlockState state, Level level, BlockPos pos, Player player, boolean willHarvest, FluidState fluid)
    {
        return super.onDestroyedByPlayer(state, level, pos, player, willHarvest, Fluids.EMPTY.defaultFluidState());
    }
}
