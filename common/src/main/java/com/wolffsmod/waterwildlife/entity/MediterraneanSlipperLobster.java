package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mediterranean slipper lobster, Großer Bärenkrebs, grande cigale de mer. Its feelers are broad plates. */
public class MediterraneanSlipperLobster extends WildFish
{
    public MediterraneanSlipperLobster(EntityType<? extends MediterraneanSlipperLobster> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MEDITERRANEAN_SLIPPER_LOBSTER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mediterranean_slipper_lobster.";
    }
}
