package com.wolffsmod.waterwildlife.aquarium;

import com.wolffsmod.waterwildlife.platform.SavedBlockEntity;
import com.wolffsmod.waterwildlife.platform.StackFormat;

import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.NbtUtils;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.entity.BlockEntityType;
import net.minecraft.world.level.block.state.BlockState;

/** What lies and grows on the bottom of an aquarium of any size. */
public abstract class FurnishedEntity extends SavedBlockEntity
{
    private static final String GROUND_TAG = "Ground";
    private static final String DECORATION_TAG = "Decoration";

    private BlockState ground = Blocks.AIR.defaultBlockState();
    private BlockState decoration = Blocks.AIR.defaultBlockState();

    protected FurnishedEntity(BlockEntityType<?> type, BlockPos pos, BlockState state)
    {
        super(type, pos, state);
    }

    /** The block whose material covers its bottom, or air. */
    public BlockState ground()
    {
        return this.ground;
    }

    /** What stands on the ground, or air. */
    public BlockState decoration()
    {
        return this.decoration;
    }

    public void setGround(BlockState newGround)
    {
        this.ground = newGround;
        changed();
    }

    public void setDecoration(BlockState newDecoration)
    {
        this.decoration = newDecoration;
        changed();
    }

    @Override
    protected void write(CompoundTag tag, StackFormat format)
    {
        if (!this.ground.isAir())
            tag.put(GROUND_TAG, NbtUtils.writeBlockState(this.ground));
        if (!this.decoration.isAir())
            tag.put(DECORATION_TAG, NbtUtils.writeBlockState(this.decoration));
    }

    @Override
    protected void read(CompoundTag tag, StackFormat format)
    {
        this.ground = NbtUtils.readBlockState(BuiltInRegistries.BLOCK.asLookup(), tag.getCompound(GROUND_TAG));
        this.decoration = NbtUtils.readBlockState(BuiltInRegistries.BLOCK.asLookup(), tag.getCompound(DECORATION_TAG));
    }
}
