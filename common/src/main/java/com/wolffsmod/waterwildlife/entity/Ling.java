package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ling, Leng, lingue. The longest of the cod-like fish, lying in wait among deep rocks and wrecks. */
public class Ling extends WildFish
{
    public Ling(EntityType<? extends Ling> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LING;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ling.";
    }
}
