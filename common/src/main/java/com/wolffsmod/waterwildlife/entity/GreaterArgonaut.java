package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Greater argonaut, Großes Papierboot, argonaute. Only the female has the thin shell, and the male is a dwarf. */
public class GreaterArgonaut extends WildFish
{
    public GreaterArgonaut(EntityType<? extends GreaterArgonaut> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREATER_ARGONAUT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.greater_argonaut.";
    }
}
