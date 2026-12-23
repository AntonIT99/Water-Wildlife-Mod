package com.wolffsmod.waterwildlife.aquarium;

import com.wolffsmod.waterwildlife.platform.HandledBlock;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.BlockGetter;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.RenderShape;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.StateDefinition;
import net.minecraft.world.level.block.state.properties.BooleanProperty;
import net.minecraft.world.level.pathfinder.PathComputationType;
import net.minecraft.world.level.storage.loot.LootParams;
import net.minecraft.world.level.storage.loot.parameters.LootContextParams;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.shapes.CollisionContext;
import net.minecraft.world.phys.shapes.VoxelShape;

import java.util.List;

/** A small aquarium of half a block for one little fish. It can be carried away with everything in it. */
public class CubeBlock extends HandledBlock
{
    public static final BooleanProperty LIT = AquariumBlock.LIT;
    /** Its size compared with a whole block. */
    public static final float SCALE = 0.5F;
    private static final VoxelShape SHAPE = Block.box(4, 0, 4, 12, 8, 12);

    public CubeBlock(Properties properties)
    {
        super(properties);
        registerDefaultState(this.stateDefinition.any().setValue(LIT, false));
    }

    @Override
    protected void createBlockStateDefinition(StateDefinition.Builder<Block, BlockState> builder)
    {
        builder.add(LIT);
    }

    @Override
    public VoxelShape getShape(BlockState state, BlockGetter level, BlockPos pos, CollisionContext context)
    {
        return SHAPE;
    }

    @Override
    public RenderShape getRenderShape(BlockState state)
    {
        return RenderShape.MODEL;
    }

    @Override
    public boolean propagatesSkylightDown(BlockState state, BlockGetter level, BlockPos pos)
    {
        return true;
    }

    @Override
    public float getShadeBrightness(BlockState state, BlockGetter level, BlockPos pos)
    {
        return 1.0F;
    }

    @Override
    protected boolean isPassable(BlockState state, PathComputationType type)
    {
        return false;
    }

    @Override
    public BlockEntity newBlockEntity(BlockPos pos, BlockState state)
    {
        return new CubeEntity(pos, state);
    }

    @Override
    protected InteractionResult touch(BlockState state, Level level, BlockPos pos, Player player, InteractionHand hand, BlockHitResult hit)
    {
        return new CubeHandling(state, level, pos, player, hand).touch();
    }

    @Override
    public void setPlacedBy(Level level, BlockPos pos, BlockState state, @Nullable LivingEntity placer, ItemStack stack)
    {
        super.setPlacedBy(level, pos, state, placer, stack);
        if (!level.isClientSide() && level.getBlockEntity(pos) instanceof CubeEntity cube && cube.wasLit())
            level.setBlock(pos, state.setValue(LIT, true), Block.UPDATE_ALL);
    }

    /** No loot table can pack a block with its content in the same way on both versions. */
    @Override
    public List<ItemStack> getDrops(BlockState state, LootParams.Builder params)
    {
        return params.getOptionalParameter(LootContextParams.BLOCK_ENTITY) instanceof CubeEntity cube ? List.of(cube.packed(state)) : super.getDrops(state, params);
    }
}
