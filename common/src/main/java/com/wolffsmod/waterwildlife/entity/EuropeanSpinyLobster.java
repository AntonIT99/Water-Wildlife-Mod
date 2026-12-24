package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European spiny lobster, Europäische Languste, langouste rouge. No claws, but antennae longer than its body. */
public class EuropeanSpinyLobster extends WildFish
{
    public EuropeanSpinyLobster(EntityType<? extends EuropeanSpinyLobster> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_SPINY_LOBSTER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_spiny_lobster.";
    }
}
