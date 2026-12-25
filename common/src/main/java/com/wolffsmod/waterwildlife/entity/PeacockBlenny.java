package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Peacock blenny, Pfauenschleimfisch, blennie paon. The male wears a helmet and a blue-ringed spot behind the eye. */
public class PeacockBlenny extends WildFish
{
    public PeacockBlenny(EntityType<? extends PeacockBlenny> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PEACOCK_BLENNY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.peacock_blenny.";
    }
}
