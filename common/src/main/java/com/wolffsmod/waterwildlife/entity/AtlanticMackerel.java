package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic mackerel, Makrele, maquereau. Always on the move, in shoals of open water. */
public class AtlanticMackerel extends WildFish
{
    public AtlanticMackerel(EntityType<? extends AtlanticMackerel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_MACKEREL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_mackerel.";
    }
}
