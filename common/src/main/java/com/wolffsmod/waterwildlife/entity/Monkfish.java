package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Monkfish or angler, Seeteufel, lotte. Flat, all mouth, with a lure on its head. */
public class Monkfish extends WildFish
{
    public Monkfish(EntityType<? extends Monkfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MONKFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.monkfish.";
    }
}
