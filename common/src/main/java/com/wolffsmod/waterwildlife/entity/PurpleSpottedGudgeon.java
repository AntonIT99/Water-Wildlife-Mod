package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Purple-spotted gudgeon, Violettgepunktete Schläfergrundel, dormeur à taches pourpres. The male fans the eggs. */
public class PurpleSpottedGudgeon extends WildFish
{
    public PurpleSpottedGudgeon(EntityType<? extends PurpleSpottedGudgeon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PURPLE_SPOTTED_GUDGEON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.purple_spotted_gudgeon.";
    }
}
