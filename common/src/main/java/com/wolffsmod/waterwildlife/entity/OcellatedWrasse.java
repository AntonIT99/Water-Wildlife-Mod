package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ocellated wrasse, Augenfleck-Lippfisch, crénilabre ocellé. The smallest wrasse of its shores; males build nests of algae. */
public class OcellatedWrasse extends WildFish
{
    public OcellatedWrasse(EntityType<? extends OcellatedWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.OCELLATED_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ocellated_wrasse.";
    }
}
