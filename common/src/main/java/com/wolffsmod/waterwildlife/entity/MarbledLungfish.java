package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Marbled lungfish, Äthiopischer Lungenfisch, protoptère éthiopien. Feels its way through African swamps on threads instead of fins. */
public class MarbledLungfish extends WildFish
{
    public MarbledLungfish(EntityType<? extends MarbledLungfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MARBLED_LUNGFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.marbled_lungfish.";
    }
}
