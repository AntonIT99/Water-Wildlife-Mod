package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sand tiger shark, Sandtigerhai, requin-taureau. Looks fierce with its bared teeth, but is placid. */
public class SandTigerShark extends WildFish
{
    public SandTigerShark(EntityType<? extends SandTigerShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SAND_TIGER_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sand_tiger_shark.";
    }
}
