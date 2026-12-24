package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European flounder, Flunder, flet. A flatfish that swims up rivers. */
public class EuropeanFlounder extends WildFish
{
    public EuropeanFlounder(EntityType<? extends EuropeanFlounder> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_FLOUNDER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_flounder.";
    }
}
