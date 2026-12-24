package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common bottlenose dolphin, Großer Tümmler, grand dauphin. The best known of all dolphins. */
public class BottlenoseDolphin extends WildFish
{
    public BottlenoseDolphin(EntityType<? extends BottlenoseDolphin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BOTTLENOSE_DOLPHIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bottlenose_dolphin.";
    }
}
