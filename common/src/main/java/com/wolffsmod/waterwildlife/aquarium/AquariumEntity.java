package com.wolffsmod.waterwildlife.aquarium;

import com.wolffsmod.waterwildlife.platform.StackFormat;
import com.wolffsmod.waterwildlife.registry.WildlifeBlocks;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.world.Container;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.state.BlockState;

import java.util.ArrayList;
import java.util.List;

/**
 * What lies and grows in one block of an aquarium, and the food that is kept there. The animals of the whole tank eat from every
 * block's food, so it does not matter where a hopper puts it.
 */
public class AquariumEntity extends FurnishedEntity implements Container
{
    private static final String FOOD_TAG = "Food";
    private static final String HATCH_TAG = "Hatch";

    private ItemStack food = ItemStack.EMPTY;
    @Nullable
    private Direction hatch;

    public AquariumEntity(BlockPos pos, BlockState state)
    {
        super(WildlifeBlocks.AQUARIUM.get(), pos, state);
    }

    /** The side with a door for people in it, or null. */
    @Nullable
    public Direction hatch()
    {
        return this.hatch;
    }

    public void setHatch(@Nullable Direction side)
    {
        this.hatch = side;
        changed();
    }

    /** Everything that somebody put into this block. */
    List<ItemStack> contents()
    {
        List<ItemStack> all = new ArrayList<>(List.of(new ItemStack(ground().getBlock()), new ItemStack(decoration().getBlock()), this.food));
        if (this.hatch != null)
            all.add(new ItemStack(WildlifeItems.AQUARIUM_HATCH.get()));
        all.removeIf(ItemStack::isEmpty);
        return all;
    }

    // ---- food

    public static boolean isFood(ItemStack stack)
    {
        return stack.is(WildlifeItems.PLANT_FISH_FOOD) || stack.is(WildlifeItems.ANIMAL_FISH_FOOD);
    }

    public ItemStack food()
    {
        return this.food;
    }

    @Override
    public int getContainerSize()
    {
        return 1;
    }

    @Override
    public boolean isEmpty()
    {
        return this.food.isEmpty();
    }

    @Override
    public ItemStack getItem(int slot)
    {
        return this.food;
    }

    @Override
    public ItemStack removeItem(int slot, int amount)
    {
        ItemStack taken = this.food.split(amount);
        fed();
        return taken;
    }

    @Override
    public ItemStack removeItemNoUpdate(int slot)
    {
        ItemStack taken = this.food;
        this.food = ItemStack.EMPTY;
        return taken;
    }

    @Override
    public void setItem(int slot, ItemStack stack)
    {
        this.food = stack;
        fed();
    }

    /** Nobody sees the food, so nothing has to be drawn anew. The tank remembers where there is some. */
    private void fed()
    {
        setChanged();
        if (this.level != null)
            Aquariums.changed(this.level, this.worldPosition);
    }

    @Override
    public boolean canPlaceItem(int slot, ItemStack stack)
    {
        return isFood(stack);
    }

    /** A hopper under a tank would otherwise eat what is meant for the fish. */
    @Override
    public boolean canTakeItem(Container target, int slot, ItemStack stack)
    {
        return false;
    }

    @Override
    public boolean stillValid(Player player)
    {
        return Container.stillValidBlockEntity(this, player);
    }

    @Override
    public void clearContent()
    {
        this.food = ItemStack.EMPTY;
        fed();
    }

    // ---- saving

    @Override
    protected void write(CompoundTag tag, StackFormat format)
    {
        super.write(tag, format);
        if (!this.food.isEmpty())
            tag.put(FOOD_TAG, format.write(this.food));
        if (this.hatch != null)
            tag.putString(HATCH_TAG, this.hatch.getSerializedName());
    }

    @Override
    protected void read(CompoundTag tag, StackFormat format)
    {
        super.read(tag, format);
        this.food = tag.contains(FOOD_TAG) ? format.read(tag.getCompound(FOOD_TAG)) : ItemStack.EMPTY;
        this.hatch = Direction.byName(tag.getString(HATCH_TAG));
    }
}
