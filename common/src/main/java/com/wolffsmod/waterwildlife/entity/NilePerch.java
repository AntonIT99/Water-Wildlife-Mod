package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Nile perch, Nilbarsch, perche du Nil. The largest hunter of hot rivers and lakes. */
public class NilePerch extends WildFish
{
    public NilePerch(EntityType<? extends NilePerch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NILE_PERCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.nile_perch.";
    }
}
