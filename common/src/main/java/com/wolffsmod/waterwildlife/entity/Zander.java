package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Zander, Zander, sandre. Hunts in murky water. */
public class Zander extends WildFish
{
    public Zander(EntityType<? extends Zander> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ZANDER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.zander.";
    }
}
